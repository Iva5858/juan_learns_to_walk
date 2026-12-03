"""Juan v7 for training: biped_v7_mujoco/mjcf/biped_v7.xml (the new CAD export) made to follow the project's
conventions, so every script, test and policy can use it in place of juan/rl_scene.xml.

    python scripts/model/build_v7.py                          # every part placed and weighed (parts_mass_properties.json)
    python scripts/model/build_v7.py --parts none             # the weighed groups only (measured_weights.json)
    python scripts/model/build_v7.py --total-mass 1.627       # every body scaled alike to a total (kg)
    python scripts/model/build_v7.py --total-mass 0           # keep the BOM estimate (1825.6 g)
    python scripts/model/build_v7.py --bom BOM.csv            # per body from a BOM sheet (CSV)

Writes, next to the source (which is never changed): rl_robot.xml + rl_scene.xml (timestep 2 ms), and
rl_robot_fine.xml + rl_scene_fine.xml (1 ms, stiffer contact: about half the sinking, half the speed).
Use it: train.py --robot model_path=biped_v7_mujoco/mjcf/rl_scene.xml (the walk tests: --model).

What changes from the source (the current model, juan/rl_scene.xml, is the reference, read at build time):
  * names: torso -> body, left_hip -> left_hip_link, ... (the names the code and the dashboard use)
  * the right leg's pitch, knee and ankle axes -y -> +y: the training convention (positive = the leg or shin
    swings back, on both legs; robot/joints.py maps it to the servos)
  * joint limits, damping, armature, friction loss and the servo gains: copied from the current model
  * the body frame: origin on the floor under the hips, as in the current model (the torso's own frame sits at
    the hip roll axis), so positions on the torso (IMU, the head camera in robot/sim.py) keep their meaning
  * masses: by default each body's mass, centre of mass and inertia summed from its parts at their CAD places
    (parts_mass_properties.json: 412 parts, scaled to the weighed groups). Else per body from the weighed groups
    (measured_weights.json: each leg split in the CAD's proportions), scaled alike to --total-mass, or from --bom;
    then a body's inertia scales with its mass and its centre of mass stays the CAD's
  * keyframe "home": the crouch (hip pitch -0.4, knee 0.8, ankle -0.4 rad), soles just touching the floor
  * colours: the torso, the ankle/foot parts and the soles black, as built (COLORS)
Shapes, collision pieces, contact settings, the IMU site and the sensors are the source's.
"""
import argparse
import collections
import copy
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from biped_rl.robots import PROJECT

SOURCE = PROJECT / "biped_v7_mujoco" / "mjcf" / "biped_v7.xml"
REFERENCE = PROJECT / "juan" / "rl_scene.xml"
MEASURED = PROJECT / "biped_v7_mujoco" / "measured_weights.json"
PARTS = PROJECT / "biped_v7_mujoco" / "parts_mass_properties.json"
HOME = {"hip_roll": 0.0, "hip_pitch": -0.4, "knee": 0.8, "ankle": -0.4}
LEGS = ("hip", "thigh", "shin", "foot")
BLACK = "0.08 0.08 0.09 1"   # the printed torso (with the lattice head), the ankle/foot parts and the TPU soles, as built
COLORS = {"torso_pla": BLACK, "left_foot_pla": BLACK, "right_foot_pla": BLACK, "left_foot_tpu": BLACK,
          "right_foot_tpu": BLACK}   # visual meshes only: no effect on the physics
FINE = {"timestep": "0.001", "collision": "0.002 1", "sole": "0.004 1"}   # the source README's harder-impact setting


def fmt(v):
    return " ".join(f"{x:.6g}" for x in np.atleast_1d(v))


def reference():
    """The current model's joints and servos, by joint name."""
    m = mujoco.MjModel.from_xml_path(str(REFERENCE))
    joints = {}
    for j in range(1, m.njnt):
        dof = m.jnt_dofadr[j]
        joints[m.joint(j).name] = {"range": m.jnt_range[j], "damping": m.dof_damping[dof],
                                   "armature": m.dof_armature[dof], "frictionloss": m.dof_frictionloss[dof]}
    a = 0
    servo = {"kp": m.actuator_gainprm[a, 0], "forcerange": m.actuator_forcerange[a]}
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    hip_z = d.xanchor[m.joint("left_hip_roll").id][2]   # the hip roll axis's height in the body frame
    return joints, servo, hip_z


def bom_grams(path):
    """Grams per body from the BOM sheet (CSV): 'Total used (g)' summed by 'Sim body'; leg rows hold both legs."""
    grams = collections.defaultdict(float)
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        body = (r.get("Sim body") or "").strip()
        if body:
            grams[body] += float(str(r["Total used (g)"]).replace(",", ""))
    out = {"body": grams["torso"]}
    for k in LEGS:
        out[f"left_{k}_link"] = out[f"right_{k}_link"] = grams[k] / 2
    return out


def measured_grams(path, cad_kg):
    """Grams per body from measured_weights.json: each check's difference spread equally over its parts (in order),
    the torso's parts summed, each leg split over hip, thigh and shin as the CAD's masses (`cad_kg`, by body) are."""
    m = json.loads(Path(path).read_text())
    g = {name: p["g"] for name, p in m["parts"].items()}
    for check in m.get("checks", []):
        names = list(g) if check["parts"] == "all" else check["parts"]
        extra = (check["g"] - sum(g[n] for n in names)) / len(names)
        for n in names:
            g[n] += extra
    by = collections.defaultdict(float)
    for name, p in m["parts"].items():
        by[p["body"]] += g[name]
    out = {"body": by["torso"], "left_foot_link": by["left_foot"], "right_foot_link": by["right_foot"]}
    for side in ("left", "right"):
        links = [f"{side}_{k}_link" for k in ("hip", "thigh", "shin")]
        cad = sum(cad_kg[n] for n in links)
        out.update({n: by[f"{side}_leg"] * cad_kg[n] / cad for n in links})
    return out


def parts_inertials(path):
    """Per body of the source (torso, left_hip, ...): (mass kg, centre of mass in the body frame m, inertia about it
    kg m2), summed from every part's mass, centre and own inertia (parallel axis); body axes = robot axes."""
    d = json.loads(Path(path).read_text())
    out = {}
    for link, origin in d["origin_mm"].items():
        parts = [p for p in d["parts"] if p["link"] == link]
        m = np.array([p["mass_g"] / 1000 for p in parts])
        c = np.array([p["com_mm"] for p in parts]) / 1000
        com = (m[:, None] * c).sum(0) / m.sum()
        inertia = np.zeros((3, 3))
        for mi, ci, p in zip(m, c, parts):
            r = ci - com
            inertia += mi * np.array(p["inertia_per_kg"]) + mi * (r @ r * np.eye(3) - np.outer(r, r))
        out[link] = (m.sum(), com - np.array(origin) / 1000, inertia)
    return out


def convert(root, joints, servo, hip_z, total_mass, grams, parts=None):
    default = root.find("default")
    j = default.find("joint")
    for k in ("damping", "armature", "frictionloss", "range"):
        j.attrib.pop(k, None)
    p = default.find("position")
    p.attrib.clear()
    p.set("kp", fmt(servo["kp"]))
    p.set("forcerange", fmt(servo["forcerange"]))

    bodies = list(root.iter("body"))
    for b in bodies if parts else ():                       # before renaming and the torso shift: the source's frames
        m, com, inertia = parts[b.get("name")]
        inn = b.find("inertial")
        inn.set("mass", f"{m:.6g}")
        inn.set("pos", fmt(com))
        inn.set("fullinertia", fmt(inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]))
    for b in bodies:
        name = b.get("name")
        b.set("name", "body" if name == "torso" else f"{name}_link")
    for jt in root.find("worldbody").iter("joint"):
        ref = joints[jt.get("name")]
        if jt.get("name").startswith("right_") and jt.get("axis") == "0 -1 0":
            jt.set("axis", "0 1 0")
        jt.set("range", fmt(ref["range"]))
        for k in ("damping", "armature", "frictionloss"):
            jt.set(k, fmt(ref[k]))
    for a in root.find("actuator"):
        a.set("inheritrange", "1")
    for g in root.find("worldbody").iter("geom"):
        if g.get("mesh") in COLORS:
            g.set("rgba", COLORS[g.get("mesh")])

    torso = bodies[0]
    torso.set("pos", "0 0 0")
    shift = np.array([0.0, 0.0, hip_z])
    for child in torso:
        if child.tag in ("body", "site", "geom", "inertial"):
            child.set("pos", fmt(np.array([float(x) for x in child.get("pos", "0 0 0").split()]) + shift))

    masses = {b.get("name"): float(b.find("inertial").get("mass")) for b in bodies}
    if parts:
        grams = {n: m * 1000 for n, m in masses.items()}   # already the weighed masses: no scaling
    elif callable(grams):
        grams = grams(masses)
    if grams:
        scale = {n: grams[n] / 1000 / masses[n] for n in masses}
    else:
        s = total_mass / sum(masses.values()) if total_mass else 1.0
        scale = dict.fromkeys(masses, s)
    for b in bodies:
        inn, s = b.find("inertial"), scale[b.get("name")]
        inn.set("mass", f"{masses[b.get('name')] * s:.6g}")
        inn.set("fullinertia", " ".join(f"{float(v) * s:.6g}" for v in inn.get("fullinertia").split()))
    root.remove(root.find("keyframe"))
    root.set("model", "juan_v7")
    return sum(masses[n] * scale[n] for n in masses)


def home_key(scene_path):
    """The crouch with the lowest collision point of the robot on the floor."""
    m = mujoco.MjModel.from_xml_path(str(scene_path))
    d = mujoco.MjData(m)
    d.qpos[3] = 1.0
    for j in range(1, m.njnt):
        d.qpos[m.jnt_qposadr[j]] = HOME[m.joint(j).name.split("_", 1)[1]]
    mujoco.mj_forward(m, d)
    low = np.inf
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
            low = min(low, (d.geom_xpos[g] + m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min())
    d.qpos[2] = -low
    return d.qpos.copy(), d.qpos[7:].copy()


def principal_inertia(root, out_dir):
    """fullinertia -> diaginertia + quat (the same body, as MuJoCo compiles it): the training's physics-only
    loader (env.load_physics_model) sets bodies' inertia as principal moments."""
    tmp = out_dir / ".build_v7_tmp.xml"
    tmp.write_text(ET.tostring(root, encoding="unicode"))
    try:
        m = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink()
    for b in root.find("worldbody").iter("body"):
        i, inn = m.body(b.get("name")).id, b.find("inertial")
        inn.attrib.pop("fullinertia")
        inn.set("pos", fmt(m.body_ipos[i]))
        inn.set("quat", fmt(m.body_iquat[i]))
        inn.set("diaginertia", fmt(m.body_inertia[i]))


def write(root, out_dir, suffix, fine):
    root = copy.deepcopy(root)
    if fine:
        root.find("option").set("timestep", FINE["timestep"])
        for c in root.find("default").iter("default"):
            if c.get("class") in ("collision", "sole"):
                c.find("geom").set("solref", FINE[c.get("class")])
    robot = out_dir / f"rl_robot{suffix}.xml"
    scene = out_dir / f"rl_scene{suffix}.xml"
    ET.indent(root, space="  ")
    robot.write_text(ET.tostring(root, encoding="unicode") + "\n")
    src_scene = ET.parse(out_dir / "scene.xml").getroot()
    src_scene.find("include").set("file", robot.name)
    src_scene.set("model", "juan_v7 scene")
    scene.write_text(ET.tostring(src_scene, encoding="unicode") + "\n")
    qpos, ctrl = home_key(scene)
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="home", qpos=fmt(qpos), ctrl=fmt(ctrl))
    robot.write_text(ET.tostring(root, encoding="unicode") + "\n")
    return scene


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--parts", default=str(PARTS), help="every part's mass and place (default parts_mass_properties.json); "
                   "'none': whole bodies scaled to the weighed groups")
    p.add_argument("--measured", type=Path, default=MEASURED, help="the weighed parts (default: measured_weights.json)")
    p.add_argument("--total-mass", type=float, help="kg: every body scaled alike instead; 0 keeps the source's masses")
    p.add_argument("--bom", type=Path, help="BOM sheet as CSV: per-body masses from 'Total used (g)'")
    a = p.parse_args()
    joints, servo, hip_z = reference()
    root = ET.parse(a.source, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))).getroot()
    grams = (bom_grams(a.bom) if a.bom else None if a.total_mass is not None
             else (lambda cad: measured_grams(a.measured, cad)))
    parts = (parts_inertials(a.parts) if a.parts != "none" and a.total_mass is None and not a.bom else None)
    total = convert(root, joints, servo, hip_z, a.total_mass, grams, parts)
    principal_inertia(root, a.source.parent)
    for suffix, fine in (("", False), ("_fine", True)):
        scene = write(root, a.source.parent, suffix, fine)
        print(f"wrote {scene.relative_to(PROJECT)}")
    print(f"mass {total * 1000:.1f} g; servos kp {servo['kp']:g}, {servo['forcerange'][1]:g} Nm; "
          f"body frame {hip_z * 1000:.1f} mm below the hip roll axis")


if __name__ == "__main__":
    main()

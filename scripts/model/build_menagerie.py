"""Build a MuJoCo Menagerie folder for Juan from biped_v7_mujoco/mjcf/rl_robot.xml (the model the robot's policies
are trained on).

    uv run --no-project --with fast-simplification python scripts/model/build_menagerie.py \
        [--out out/menagerie_juan/juan_biped] [--keep 0.6]

What changes from rl_robot.xml (biped_v7_mujoco/ itself is not changed):
* the servos are the ones fitted to the robot (biped_rl/robots/juan.py, MEASURED_*): kp 30 N*m/rad, kv 0.2 N*m*s/rad,
  +-3.2 N*m. The training environment adds what MJCF can't express: the torque-speed line (no torque left at 4.3 rad/s)
  and the 60-80 ms command delay;
* the visual meshes are decimated to --keep of their faces (they are for looking at; the print files are in
  hardware/stl), with named materials instead of per-geom colors;
* joint settings move into a default class; the CAD export's comment about placeholder gains is dropped (they are
  the identified ones now).
Unchanged: bodies, joints, masses and inertias (1694 g), the 289 convex collision pieces and their contact settings,
the sensors, the home keyframe.
"""

import argparse
import pathlib
import shutil
import struct
import xml.etree.ElementTree as ET

import fast_simplification
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "biped_v7_mujoco" / "mjcf" / "rl_robot.xml"

KP, KV, STALL = 30.0, 0.2, 3.2          # biped_rl/robots/juan.py: MEASURED_KP, KD, MEASURED_STALL_TORQUE
JOINT = {"damping": "0.02", "armature": "0.001", "frictionloss": "0.02"}
MATERIALS = {   # rgba in rl_robot.xml -> material
    "0.08 0.08 0.09 1": "black_pla",
    "0.80 0.81 0.84 1": "grey_pla",
    "0.18 0.19 0.22 1": "servo",
}


def read_stl(path):
    """Binary STL -> welded vertices (0.2 mm) and faces."""
    data = path.read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    tri = rec["v"].reshape(-1, 3).astype(np.float64)
    _, first, inv = np.unique(np.round(tri / 2e-4).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = inv.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return tri[first], f


def write_stl(path, v, f):
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as fh:
        fh.write(b"juan".ljust(80, b" "))
        fh.write(struct.pack("<I", len(f)))
        fh.write(rec.tobytes())


def build(out, keep):
    src_assets = SRC.parent / "assets"
    assets = out / "assets"
    if assets.exists():
        shutil.rmtree(assets)
    assets.mkdir(parents=True)
    tree = ET.parse(SRC)
    root = tree.getroot()
    root.set("model", "juan")

    # defaults: one class for the robot, holding the joint settings and the fitted servo
    default = root.find("default")
    default.set("class", "juan")
    for k, v in JOINT.items():
        default.find("joint").set(k, v)
    pos = default.find("position")
    pos.attrib.clear()
    pos.attrib.update({"kp": f"{KP:g}", "kv": f"{KV:g}", "forcerange": f"-{STALL:g} {STALL:g}", "inheritrange": "1"})
    outer = ET.Element("default")
    root.remove(default)
    outer.append(default)
    root.insert(list(root).index(root.find("asset")), outer)
    for j in root.find("worldbody").iter("joint"):
        for k in JOINT:
            j.attrib.pop(k, None)
    for a in root.find("actuator"):
        a.attrib.pop("inheritrange", None)
        a.set("class", "juan")
    root.find("worldbody").find("body").set("childclass", "juan")

    # materials; visual meshes decimated, collision meshes copied as they are
    asset = root.find("asset")
    for i, (rgba, name) in enumerate(MATERIALS.items()):
        asset.insert(i, ET.Element("material", {"name": name, "rgba": rgba}))
    visual = set()
    for g in root.iter("geom"):
        if g.get("class") == "visual":
            visual.add(g.get("mesh"))
            g.set("material", MATERIALS[g.attrib.pop("rgba")])
    faces = 0
    for m in asset.findall("mesh"):
        f = src_assets / m.get("file")
        if m.get("name") in visual:
            v, fc = read_stl(f)
            target = max(int(len(fc) * keep), 2000)
            if len(fc) > target:
                v, fc = fast_simplification.simplify(v.astype(np.float32), fc.astype(np.int32), 1.0 - target / len(fc))
            write_stl(assets / f.name, np.asarray(v, np.float64), np.asarray(fc, np.int64))
            faces += len(fc)
        else:
            shutil.copy2(f, assets / f.name)

    ET.indent(tree, space="  ")
    (out / "juan.xml").write_text(ET.tostring(root, encoding="unicode") + "\n")
    print(f"{out / 'juan.xml'}: {len(visual)} visual meshes, {faces} faces; "
          f"{sum(p.stat().st_size for p in assets.iterdir()) / 1e6:.1f} MB of meshes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "out" / "menagerie_juan" / "juan_biped"))
    ap.add_argument("--keep", type=float, default=0.6, help="share of the visual meshes' faces to keep")
    a = ap.parse_args()
    build(pathlib.Path(a.out), a.keep)

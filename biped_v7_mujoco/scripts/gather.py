"""Gather the robot for simulation (robot frame, mm, standing, joints at zero):
every part of the v6 sim assembly with its placement, with the parts that changed swapped for their latest versions,
each tagged as 'structure' (shown and used for collision: printed parts, servo bodies) or 'lumped' (mass only:
electronics, batteries, horns, screws, inserts, cables, connectors), with its mass.
Writes parts.pkl and joints.json."""
import sys, json, csv, collections, pickle, re
sys.path.insert(0, "/home/claude/robot/v3w")
import numpy as np, trimesh
from OCP.BRepTools import BRepTools
from OCP.TopoDS import TopoDS_Shape
from OCP.BRep import BRep_Builder
from asm_helpers import to_tm
from leg_generator import Z_ANKLE, Z_KNEE, Z_HIP
IDX = "/home/claude/robot/sim7/v6idx"
L = json.load(open(f"{IDX}/index.json"))["leaves"]

def brep_mesh(path, lin=0.05, ang=0.3):
    for l, a in ((lin, ang), (lin / 2, ang / 2), (lin / 4, ang / 3)):
        s = TopoDS_Shape(); BRepTools.Read_s(s, path, BRep_Builder()); t = to_tm(s, l, a)
        if t.is_watertight: return t
    return t

LINK = {"body": "torso", "left_hip_link": "left_hip", "left_thigh_link": "left_thigh", "left_shin_link": "left_shin",
        "left_foot_link": "left_foot", "right_hip_link": "right_hip", "right_thigh_link": "right_thigh",
        "right_shin_link": "right_shin", "right_foot_link": "right_foot"}
ZOFF = {"hip": Z_HIP, "thigh": Z_KNEE, "shin": Z_ANKLE}
LEGS = "/home/claude/robot/legs7/out10"
# printed parts: sliced weight at the owner's settings (PLA 4 walls 20 % body/head, 4 walls 25 % legs/feet; TPU 3 walls 20 %)
PRINTED = {
    "5_pelvis": ("pelvis v5 (eyelets)", 264.76, "PLA", "/home/claude/robot/v5parts/pelvis_v5.brep"),
    "6_battery_door": ("slide door", 12.67, "PLA", "/home/claude/robot/v4parts/slide_door.brep"),
    "7_head_tray": ("head tray v4", 50.56, "PLA", "/home/claude/robot/v4parts/tray_v4.brep"),
    "8_head_shelf_v4": ("head shelf v4", 43.54, "PLA", None),
    "9_head_cover_lattice": ("lattice head v2", 59.2, "PLA", "/home/claude/robot/final/cover_v2_robotframe.stl"),
    "debug-board holder (BusLinker case v2, USB corner opened)": ("debug-board holder", 9.13, "PLA", None),
    "4_ankle_foot": ("foot", 41.74, "PLA", None), "4_ankle_foot_mirrored": ("foot", 41.74, "PLA", None),
    "4s_sole_v4_rolled_TPU": ("rolled sole v4", 23.18, "TPU", None), "4s_sole_v4_rolled_TPU_mirrored": ("rolled sole v4", 23.18, "TPU", None),
}
LEGW = {"1a_hip_inboard_GD": 24.60, "1b_hip_outboard_GD": 31.59, "2a_thigh_inboard_GD": 23.88,
        "2b_thigh_outboard_GD": 28.64, "3a_shin_inboard_GD": 23.48, "3b_shin_outboard_GD": 28.38}
for k, w in LEGW.items():
    PRINTED[k] = (k.replace("_GD", " v10"), w, "PLA", f"{LEGS}/{k}_linkframe.brep")
    PRINTED[k + "_mirrored"] = (k.replace("_GD", " v10"), w, "PLA", f"{LEGS}/{k}_linkframe.brep")

rows = list(csv.DictReader(open("/mnt/user-data/outputs/v6/Mass_Table_v6.csv")))
bypart = collections.defaultdict(list)
for r in rows: bypart[r["part"]].append(float(r["mass g"]))
BUSLINKER = {"circuit board 40 x 25", "screw terminal (battery in)", "USB socket", "servo socket A", "servo socket B",
             "serial port", "Vin jumper", "chip 1", "chip 2", "capacitor 100 uF"}

parts, joints, imu = [], {}, None
mir = np.diag([1.0, -1.0, 1.0, 1.0])
for l in L:
    pn = l["proto_name"]; link = LINK[l["path"][1]]
    M = np.eye(4); M[:3, :] = np.array(l["M"])
    if pn.startswith("JOINT MARKER"):
        j = re.search(r"dof_(\w+)", pn).group(1)
        joints.setdefault(j, {})["point_mm"] = M[:3, 3].round(3).tolist()
        # marker disc lies in the proto's x-z plane: its axis is the proto's +y turned by M
        joints[j]["axis"] = (M[:3, :3] @ [0, 1, 0]).round(6).tolist()
        joints[j].setdefault("links", set()).add(link)
        continue
    if pn.startswith("IMU frame marker"):
        imu = M.round(6).tolist(); continue
    if pn in PRINTED:
        nice, mass, mat, src = PRINTED[pn]
        if src is None:
            t = brep_mesh(f"{IDX}/protos/{l['proto']}.brep", 0.03, 0.2); t.apply_transform(M)
        elif src.endswith(".stl"):
            t = trimesh.load(src)
        elif src.startswith(LEGS):
            t = brep_mesh(src, 0.03, 0.2)
            kind = pn.split("_")[1]
            t.apply_translation([0, 50.0, ZOFF[kind]])
            if pn.endswith("_mirrored"): t.apply_transform(mir)
        else:
            t = brep_mesh(src, 0.03, 0.2)
        parts.append(dict(link=link, name=nice, kind="structure", mass_g=mass, material=mat, mesh=t))
    elif pn == "HTD-35H servo body":
        t = brep_mesh(f"{IDX}/protos/{l['proto']}.brep", 0.05, 0.3); t.apply_transform(M)
        parts.append(dict(link=link, name="HTD-35H servo", kind="structure", mass_g=64.0, material="servo (datasheet)", mesh=t))
    else:
        t = brep_mesh(f"{IDX}/protos/{l['proto']}.brep", 0.1, 0.5); t.apply_transform(M)
        m = float(np.mean(bypart[pn])) if pn in bypart else None
        parts.append(dict(link=link, name=pn, kind="lumped", mass_g=m, material="", mesh=t, buslinker=pn in BUSLINKER))
# BusLinker V2.2 board (8 g) shared over its sub-parts by volume
bl = [p for p in parts if p.get("buslinker")]
vt = sum(abs(p["mesh"].volume) for p in bl)
for p in bl: p["mass_g"] = 8.0 * abs(p["mesh"].volume) / vt; p["name"] = "BusLinker V2.2: " + p["name"]
# the two new bottom shell screws per leg part pair (M2 x 8 + insert, 0.27 + 0.12 g), link frame (+-15.08, -1.5, -14.5)
for side, sy in (("left", 1), ("right", -1)):
    for kind in ("hip", "thigh", "shin"):
        for sx in (1, -1):
            c = np.array([sx * 15.08, sy * (50.0 - 1.5), ZOFF[kind] - 14.5])
            t = trimesh.creation.cylinder(radius=1.0, height=10.0); t.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            t.apply_translation(c)
            parts.append(dict(link=f"{side}_{kind}", name="M2 x 8 screw + insert (new bottom pair)", kind="lumped", mass_g=0.39, material="steel/brass", mesh=t))
for j in joints.values(): j["links"] = sorted(j["links"])
miss = [p["name"] for p in parts if p["mass_g"] is None]
assert not miss, miss
pickle.dump(dict(parts=parts, joints=joints, imu=imu), open("/home/claude/robot/sim7/parts.pkl", "wb"))
tot = collections.defaultdict(float)
for p in parts: tot[(p["link"], p["kind"])] += p["mass_g"]
for k in sorted(tot): print(k, round(tot[k], 1))
print("total", round(sum(tot.values()), 1), "g;", len(parts), "parts")
print(json.dumps(joints, indent=0)); print("imu", imu)
print("non-watertight structure meshes:", [p["name"] for p in parts if p["kind"] == "structure" and not p["mesh"].is_watertight])

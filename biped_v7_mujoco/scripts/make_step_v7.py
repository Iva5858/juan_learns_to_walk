"""Sim STEP v7 for Onshape / Fusion: one sub-assembly per robot body (torso, left/right hip, thigh, shin, foot), with
  - every printed part at its latest version and the 8 servos (shown and used for collision),
  - the heavy bought parts as their simple blocks (both batteries, Raspberry Pi, regulator, BusLinker board),
  - the joint markers (ring on one side, disc on the other) to mate each joint on, and the IMU frame marker.
Left out: screws, inserts, horns, cables, connectors and the small boards (their weight is in the BOM's
'add to this part' column). Robot frame, mm, standing, joints at zero.
    python make_step_v7.py <out.step>"""
import sys, json, os, re
sys.path.insert(0, "/home/claude/robot/v3w")
import numpy as np, trimesh, fast_simplification
from OCP.BRepTools import BRepTools
from OCP.TopoDS import TopoDS_Shape, TopoDS
from OCP.BRep import BRep_Builder
from OCP.gp import gp_Trsf, gp_Vec, gp_Ax2, gp_Pnt, gp_Dir
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform, BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
from OCP.StlAPI import StlAPI_Reader
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_SHELL
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorType
from OCP.TDataStd import TDataStd_Name
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.Interface import Interface_Static
from OCP.TopLoc import TopLoc_Location
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from leg_generator import Z_ANKLE, Z_KNEE, Z_HIP
OUT = sys.argv[1]
IDX = "/home/claude/robot/sim7/v6idx"
L = json.load(open(f"{IDX}/index.json"))["leaves"]
LEGS = "/home/claude/robot/legs7/out10"
ZOFF = {"hip": Z_HIP, "thigh": Z_KNEE, "shin": Z_ANKLE}
LINK = {"body": "torso", "left_hip_link": "left_hip", "left_thigh_link": "left_thigh", "left_shin_link": "left_shin",
        "left_foot_link": "left_foot", "right_hip_link": "right_hip", "right_thigh_link": "right_thigh",
        "right_shin_link": "right_shin", "right_foot_link": "right_foot"}
NEW = {"5_pelvis": ("5_pelvis_v5", "/home/claude/robot/v5parts/pelvis_v5.brep"),
       "6_battery_door": ("6_slide_door", "/home/claude/robot/v4parts/slide_door.brep"),
       "7_head_tray": ("7_head_tray_v4", "/home/claude/robot/v4parts/tray_v4.brep"),
       "9_head_cover_lattice": ("9_head_cover_lattice_v2", "MESH")}
KEEP = {"8_head_shelf_v4": "8_head_shelf_v4", "debug-board holder (BusLinker case v2, USB corner opened)": "10_debug_board_holder",
        "4_ankle_foot": "4_ankle_foot", "4_ankle_foot_mirrored": "R4_ankle_foot", "4s_sole_v4_rolled_TPU": "4s_sole_v4_rolled_TPU",
        "4s_sole_v4_rolled_TPU_mirrored": "R4s_sole_v4_rolled_TPU", "HTD-35H servo body": "servo HTD-35H",
        "battery 3S 2200 mAh (motors)": "battery 3S 2200 mAh (motors)", "battery 3S 650 mAh (Pi)": "battery 3S 650 mAh (Pi)",
        "Raspberry Pi 4 Model B": "Raspberry Pi 4", "LM2596 regulator": "LM2596 regulator", "circuit board 40 x 25": "BusLinker V2.2 board"}
for k in ("1a_hip_inboard_GD", "1b_hip_outboard_GD", "2a_thigh_inboard_GD", "2b_thigh_outboard_GD", "3a_shin_inboard_GD", "3b_shin_outboard_GD"):
    NEW[k] = (k + "_v10", f"{LEGS}/{k}_linkframe.brep"); NEW[k + "_mirrored"] = ("R" + k + "_v10", f"{LEGS}/{k}_linkframe.brep")
BLOCK = {"HTD-35H servo body", "Raspberry Pi 4 Model B", "LM2596 regulator", "circuit board 40 x 25"}
COLOR = {"servo": (0.18, 0.19, 0.22), "TPU": (0.12, 0.12, 0.13), "battery": (0.15, 0.25, 0.6), "board": (0.1, 0.45, 0.2),
         "marker": (1.0, 0.1, 0.1), "PLA": (0.8, 0.81, 0.84)}

def read(p):
    s = TopoDS_Shape(); BRepTools.Read_s(s, p, BRep_Builder()); return s
def tf(s, M):
    t = gp_Trsf(); t.SetValues(*[float(M[i][j]) for i in range(3) for j in range(4)])
    return BRepBuilderAPI_Transform(s, t, True).Shape()
def faceted(stl, n=20000):
    m = trimesh.load(stl)
    v, f = fast_simplification.simplify(np.asarray(m.vertices, np.float64), np.asarray(m.faces), target_count=n)
    tmp = OUT + ".tmp.stl"; trimesh.Trimesh(v, f).export(tmp)
    sh = TopoDS_Shape(); StlAPI_Reader().Read(sh, tmp); os.remove(tmp)
    sew = BRepBuilderAPI_Sewing(1e-4); sew.Add(sh); sew.Perform()
    ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL); mk = BRepBuilderAPI_MakeSolid()
    while ex.More(): mk.Add(TopoDS.Shell(ex.Current())); ex.Next()
    return mk.Solid()

doc = TDocStd_Document(TCollection_ExtendedString("XCAF"))
st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()); ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
root = st.NewShape(); TDataStd_Name.Set_s(root, TCollection_ExtendedString("biped_v7_sim"))
subs = {}
for k in LINK.values():
    lab = st.NewShape(); TDataStd_Name.Set_s(lab, TCollection_ExtendedString(k)); subs[k] = lab
items = []
mir = gp_Trsf(); mir.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)))
for l in L:
    pn = l["proto_name"]; link = LINK[l["path"][1]]
    if pn in NEW:
        name, src = NEW[pn]
        if src == "MESH": s = faceted("/home/claude/robot/final/cover_v2_robotframe.stl")
        elif src.startswith(LEGS):
            s = read(src); kind = pn.split("_")[1]
            t = gp_Trsf(); t.SetTranslation(gp_Vec(0, 50.0, ZOFF[kind])); s = BRepBuilderAPI_Transform(s, t, True).Shape()
            if pn.endswith("_mirrored"): s = BRepBuilderAPI_Transform(s, mir, True).Shape()
        else: s = read(src)
        col = "PLA"
    elif pn in KEEP:
        name = KEEP[pn]; proto = read(f"{IDX}/protos/{l['proto']}.brep")
        if pn in BLOCK:                          # kept light: a plain block the size of the real part
            from OCP.Bnd import Bnd_Box
            from OCP.BRepBndLib import BRepBndLib
            from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
            b = Bnd_Box(); BRepBndLib.Add_s(proto, b); lo, hi = b.CornerMin(), b.CornerMax()
            proto = BRepPrimAPI_MakeBox(gp_Pnt(lo.X(), lo.Y(), lo.Z()), gp_Pnt(hi.X(), hi.Y(), hi.Z())).Shape()
        s = tf(proto, l["M"])
        col = "servo" if "servo" in pn else "TPU" if "TPU" in pn else "battery" if "battery" in pn else "board" if ("Pi" in pn or "regulator" in pn or "board" in pn) else "PLA"
    elif pn.startswith("JOINT MARKER") or pn.startswith("IMU frame marker"):
        name = pn.split(" (")[0] if pn.startswith("JOINT") else "IMU frame marker (frame_imu)"
        if pn.startswith("JOINT"): name = re.sub(r"JOINT MARKER (dof_\w+) (ring|disc).*", r"JOINT MARKER \1 \2", pn)
        s = tf(read(f"{IDX}/protos/{l['proto']}.brep"), l["M"]); col = "marker"
    else:
        continue
    lab = st.AddShape(s, False)
    TDataStd_Name.Set_s(lab, TCollection_ExtendedString(name))
    c = COLOR[col]; ct.SetColor(lab, Quantity_Color(c[0], c[1], c[2], Quantity_TOC_RGB), XCAFDoc_ColorType.XCAFDoc_ColorSurf)
    comp = st.AddComponent(subs[link], lab, TopLoc_Location())
    TDataStd_Name.Set_s(comp, TCollection_ExtendedString(name))
    items.append((link, name))
for k, lab in subs.items():
    comp = st.AddComponent(root, lab, TopLoc_Location()); TDataStd_Name.Set_s(comp, TCollection_ExtendedString(k))
st.UpdateAssemblies()
Interface_Static.SetCVal_s("write.step.unit", "MM")
w = STEPCAFControl_Writer(); w.SetNameMode(True); w.SetColorMode(True)
w.Transfer(doc, STEPControl_AsIs); w.Write(OUT)
import collections
c = collections.Counter(items)
for (k, n), v in sorted(c.items()): print(f"{k:12s} {n:45s} x{v}")
print("parts:", len(items))

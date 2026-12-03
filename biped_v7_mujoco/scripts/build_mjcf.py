"""Build the MuJoCo model straight from the CAD (no Onshape step needed):
  9 bodies (torso, and hip / thigh / shin / foot per side), 8 hinge joints at the servo axes found from the joint
  markers, mass / centre of mass / inertia per body from every part (printed parts at their sliced weight, servos,
  batteries, electronics, screws, cables lumped where they really sit), light visual meshes, and collision made of
  convex pieces fitted to the real shapes (CoACD) so falls and get-ups touch where the real robot touches.
    python build_mjcf.py <out dir>"""
import sys, os, json, pickle, time
import numpy as np, trimesh, coacd, manifold3d as m3d, fast_simplification
coacd.set_log_level("error")
OUT = sys.argv[1]; os.makedirs(f"{OUT}/assets", exist_ok=True)
CACHE = "/home/claude/robot/sim7/coacd_cache"; os.makedirs(CACHE, exist_ok=True)
T0 = time.time()
def log(*a): print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
D = pickle.load(open("/home/claude/robot/sim7/parts.pkl", "rb"))
P, J = D["parts"], D["joints"]
FLOOR_Z = -3.0                                          # robot frame: sole bottoms
# body tree: name, parent, joint (marker name), origin (mm, robot frame)
TREE = [("torso", None, None)]
for s in ("left", "right"):
    TREE += [(f"{s}_hip", "torso", f"{s}_hip_roll"), (f"{s}_thigh", f"{s}_hip", f"{s}_hip_pitch"),
             (f"{s}_shin", f"{s}_thigh", f"{s}_knee"), (f"{s}_foot", f"{s}_shin", f"{s}_ankle")]
ORIGIN = {"torso": np.array([0.0, 0.0, J["left_hip_roll"]["point_mm"][2]])}   # base: midway between the hip-roll axes
for b, par, j in TREE[1:]: ORIGIN[b] = np.array(J[j]["point_mm"])

def MF(t):
    t = t.copy(); t.merge_vertices()
    return m3d.Manifold(m3d.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))
def TM(M):
    me = M.to_mesh(); t = trimesh.Trimesh(np.asarray(me.vert_properties)[:, :3], np.asarray(me.tri_verts)); t.merge_vertices(); return t
def simp(t, n):
    if len(t.faces) <= n: return t
    v, f = fast_simplification.simplify(np.asarray(t.vertices, np.float64), np.asarray(t.faces), target_count=n)
    return trimesh.Trimesh(v, f)

# ---------------------------------------------------------------- inertia --
def part_inertia(p):
    """mass (kg), com (m), inertia about com (kg m^2), robot axes. Uniform density over the part's shape."""
    m = p["mass_g"] / 1000.0; t = p["mesh"]
    if t.is_watertight and abs(t.volume) > 1.0:
        u = t.copy()
        if u.volume < 0: u.invert()
        u.apply_scale(0.001); u.density = m / u.volume
        return m, np.array(u.center_mass), np.array(u.moment_inertia)
    lo, hi = t.bounds / 1000.0; e = hi - lo                      # fallback: solid box over the bounds
    I = m / 12.0 * np.diag([e[1] ** 2 + e[2] ** 2, e[0] ** 2 + e[2] ** 2, e[0] ** 2 + e[1] ** 2])
    return m, (lo + hi) / 2, I
INER = {}
for b, _, _ in TREE:
    ms, cs, Is = [], [], []
    for p in P:
        if p["link"] != b: continue
        m, c, I = part_inertia(p); ms.append(m); cs.append(c); Is.append(I)
    M = sum(ms); C = sum(m * c for m, c in zip(ms, cs)) / M
    Itot = np.zeros((3, 3))
    for m, c, I in zip(ms, cs, Is):
        d = c - C; Itot += I + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    INER[b] = (M, C - ORIGIN[b] / 1000.0, Itot)
    log(f"{b:12s} mass {M * 1000:7.1f} g  com (body frame, mm) {np.round((C - ORIGIN[b] / 1000.0) * 1000, 1)}")

# ---------------------------------------------------------------- visuals --
COL = {"PLA": "0.80 0.81 0.84 1", "TPU": "0.12 0.12 0.13 1", "servo": "0.18 0.19 0.22 1"}
VIS = {}
for b, _, _ in TREE:
    groups = {}
    for p in P:
        if p["link"] != b or p["kind"] != "structure": continue
        g = "servo" if "servo" in p["name"] else p["material"]
        groups.setdefault(g, []).append(p["mesh"])
    VIS[b] = []
    for g, ms in groups.items():
        n = {"PLA": 60000 if b == "torso" else 16000, "TPU": 4000}.get(g)
        if g == "servo": t = trimesh.util.concatenate([simp(m.convex_hull, 600).convex_hull for m in ms])   # servo case shown as its hull: light
        else: t = simp(trimesh.util.concatenate(ms), n)
        t.apply_translation(-ORIGIN[b]); t.apply_scale(0.001)
        fn = f"{b}_{g.lower()}.stl"; t.export(f"{OUT}/assets/{fn}"); VIS[b].append((fn, COL[g], len(t.faces)))
log("visual meshes written", sum(len(v) for v in VIS.values()))

# -------------------------------------------------------------- collision --
def solid(b, keep=None, drop=()):
    U = None
    for p in P:
        if p["link"] != b or p["kind"] != "structure": continue
        if keep and not any(k in p["name"] for k in keep): continue
        if any(k in p["name"] for k in drop): continue
        t = p["mesh"] if p["mesh"].is_watertight else p["mesh"].convex_hull
        U = MF(t) if U is None else U + MF(t)
    return U
def decompose(tag, M, thr, mx, nverts=64):
    f = f"{CACHE}/{tag}_{thr}_{mx}.pkl"
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    s = simp(TM(M), 30000)
    parts = coacd.run_coacd(coacd.Mesh(s.vertices / 1000.0, s.faces), threshold=thr, max_convex_hull=mx,
                            preprocess_mode="auto", max_ch_vertex=nverts, resolution=2000)
    hulls = [trimesh.Trimesh(v * 1000.0, fc).convex_hull for v, fc in parts]
    pickle.dump(hulls, open(f, "wb")); return hulls
def fit(M, hulls):
    H = None
    for h in hulls: H = MF(h) if H is None else H + MF(h)
    return (H - M).volume() / M.surface_area(), (M - H).volume()
COLL, FIT = {}, {}
THR, MX = 0.03, 32
# torso: pelvis + door + tray decomposed; the head cover's outside is convex, so one hull of it is exact for contact
S_body = solid("torso", keep=("pelvis", "door", "tray"))
h_body = decompose("torso_body", S_body, THR, MX)
cover = [p["mesh"] for p in P if p["link"] == "torso" and "lattice" in p["name"]][0]
def reduced_hull(H, n=1200):          # keep the hull's extreme vertex in n evenly spread directions: <= 1 mm from the full hull
    i = np.arange(n) + 0.5; ph = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    D = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]
    return trimesh.convex.convex_hull(H.vertices[np.unique(np.argmax(H.vertices @ D.T, axis=0))])
head_hull = reduced_hull(cover.convex_hull)          # 16k-vertex hull -> ~470 vertices: same shape, much cheaper contact
log(f"head hull {len(cover.convex_hull.vertices)} -> {len(head_hull.vertices)} vertices, volume {head_hull.volume / cover.convex_hull.volume * 100:.2f} %, "
    f"max gap {np.abs(trimesh.proximity.signed_distance(head_hull, cover.convex_hull.vertices[::20])).max():.2f} mm")
COLL["torso"] = [("torso_body", h_body), ("torso_head", [head_hull])]
FIT["torso_body"] = fit(S_body, h_body)
log("torso pieces", len(h_body) + 1)
for k in ("hip", "thigh", "shin", "foot"):
    S = solid(f"left_{k}")
    h = decompose(f"left_{k}", S, THR, MX, 96 if k == "foot" else 64)
    FIT[k] = fit(S, h)
    mir = np.diag([1.0, -1.0, 1.0, 1.0])
    hr = []
    for x in h:
        y = x.copy(); y.apply_transform(mir); y.fix_normals(); hr.append(y)
    COLL[f"left_{k}"] = [(f"left_{k}", h)]; COLL[f"right_{k}"] = [(f"right_{k}", hr)]
    log(k, len(h), "pieces; extra over the surface %.2f mm, uncovered %.2f mm3" % FIT[k])
CMESH = {}
for b, groups in COLL.items():
    CMESH[b] = []
    for tag, hulls in groups:
        for i, h in enumerate(hulls):
            u = h.copy(); u.apply_translation(-ORIGIN[b]); u.apply_scale(0.001)
            fn = f"{tag}_c{i:02d}.stl"; u.export(f"{OUT}/assets/{fn}"); CMESH[b].append((fn, "foot" in b))
log("collision pieces", sum(len(v) for v in CMESH.values()))

# ------------------------------------------------------------------- MJCF --
f3 = lambda v: " ".join(f"{x:.6g}" for x in v)
X = []; A = X.append
A('<mujoco model="biped_v7">')
A('  <!-- Built from the CAD by build_mjcf.py. Units: m, kg, rad. Robot frame: x forward, y left, z up.')
A('       Joint zero = the CAD pose (legs straight, feet flat). Left and right pitch axes are mirrored (right axis = -y),')
A('       so the same angle bends both legs the same way. Servo gains / friction / armature are starting values: identify them. -->')
A('  <compiler angle="radian" meshdir="assets" autolimits="true"/>')
A('  <option timestep="0.002" integrator="implicitfast"/>')
A('  <default>')
A('    <joint damping="0.10" armature="0.01" frictionloss="0.05" range="-2.0944 2.0944"/>')
A('    <position kp="10" forcerange="-3.4 3.4" ctrlrange="-2.0944 2.0944"/>')
A('    <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/></default>')
A('    <default class="collision"><geom type="mesh" group="3" density="0" priority="1" friction="0.5 0.005 0.0001" solref="0.004 1" solimp="0.9 0.95 0.001" rgba="0.9 0.4 0.2 0.4"/>')
A('      <default class="sole"><geom friction="1.0 0.01 0.0001" solref="0.008 1" solimp="0.9 0.95 0.001"/></default>')
A('    </default>')
A('  </default>')
A('  <asset>')
for b in VIS:
    for fn, _, _ in VIS[b]: A(f'    <mesh name="{fn[:-4]}" file="{fn}"/>')
for b in CMESH:
    for fn, _ in CMESH[b]: A(f'    <mesh name="{fn[:-4]}" file="{fn}"/>')
A('  </asset>')
A('  <worldbody>')
def body(b, depth):
    ind = "  " * depth
    par = [t for t in TREE if t[0] == b][0]
    pos = (ORIGIN[b] - (ORIGIN[par[1]] if par[1] else np.array([0, 0, FLOOR_Z]))) / 1000.0
    A(f'{ind}<body name="{b}" pos="{f3(pos)}">')
    if par[1] is None: A(f'{ind}  <freejoint name="root"/>')
    else:
        j = J[par[2]]; A(f'{ind}  <joint name="{par[2]}" axis="{f3(j["axis"])}"/>')
    m, c, I = INER[b]
    A(f'{ind}  <inertial pos="{f3(c)}" mass="{m:.5f}" fullinertia="{I[0,0]:.4e} {I[1,1]:.4e} {I[2,2]:.4e} {I[0,1]:.4e} {I[0,2]:.4e} {I[1,2]:.4e}"/>')
    for fn, rgba, _ in VIS[b]: A(f'{ind}  <geom class="visual" mesh="{fn[:-4]}" rgba="{rgba}"/>')
    for fn, sole in CMESH[b]:
        A(f'{ind}  <geom class="{"sole" if sole else "collision"}" mesh="{fn[:-4]}"/>')
    if b == "torso":
        M = np.array(D["imu"]); p = (M[:3, 3] - ORIGIN["torso"]) / 1000.0
        A(f'{ind}  <site name="imu" pos="{f3(p)}" size="0.005" rgba="1 0 0 1"/>')
    if b.endswith("foot"):
        A(f'{ind}  <site name="{b}_sole" pos="{f3((np.array([12.5, ORIGIN[b][1], FLOOR_Z]) - ORIGIN[b]) / 1000.0)}" size="0.004" rgba="0 0 1 1"/>')
    for ch in [t[0] for t in TREE if t[1] == b]: body(ch, depth + 1)
    A(f'{ind}</body>')
body("torso", 2)
A('  </worldbody>')
A('  <actuator>')
for b, par, j in TREE[1:]: A(f'    <position name="{j}" joint="{j}"/>')
A('  </actuator>')
A('  <sensor>')
A('    <framequat name="imu_quat" objtype="site" objname="imu"/>')
A('    <gyro name="imu_gyro" site="imu"/>')
A('    <accelerometer name="imu_accel" site="imu"/>')
for b, par, j in TREE[1:]: A(f'    <jointpos name="{j}_pos" joint="{j}"/>')
A('  </sensor>')
ZLOW = min(min(h.vertices[:, 2].min() for h in hs) for b in ("left_foot", "right_foot") for _, hs in COLL[b])   # lowest collision point (mm)
A(f'  <keyframe><key name="stand" qpos="0 0 {(ORIGIN["torso"][2] - ZLOW) / 1000.0:.5f} 1 0 0 0 {" ".join(["0"] * 8)}"/></keyframe>')
A('</mujoco>')
open(f"{OUT}/biped_v7.xml", "w").write("\n".join(X))
open(f"{OUT}/scene.xml", "w").write("""<mujoco model="biped_v7 scene">
  <include file="biped_v7.xml"/>
  <statistic center="0 0 0.2" extent="0.6"/>
  <visual><headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3"/><global azimuth="140" elevation="-20" offwidth="1920" offheight="1080"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="grid" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" width="300" height="300" mark="edge" markrgb="0.8 0.8 0.8"/>
    <material name="grid" texture="grid" texrepeat="5 5" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="grid" friction="0.8 0.005 0.0001"/>
  </worldbody>
</mujoco>
""")
json.dump(dict(fit={k: dict(extra_mm=round(v[0], 2), uncovered_mm3=round(v[1], 1)) for k, v in FIT.items()},
               mass_g={b: round(INER[b][0] * 1000, 1) for b in INER}, total_g=round(sum(v[0] for v in INER.values()) * 1000, 1),
               visual_faces={b: sum(x[2] for x in VIS[b]) for b in VIS}, collision_pieces={b: len(v) for b, v in CMESH.items()}),
          open(f"{OUT}/build_info.json", "w"), indent=1)
log("wrote", f"{OUT}/biped_v7.xml")

"""One light display STL of the whole robot, standing, joints at zero (mm, floor at z = 0), from the MJCF visual meshes."""
import sys, numpy as np, mujoco, trimesh, fast_simplification
m = mujoco.MjModel.from_xml_path("mjcf/scene.xml"); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id); mujoco.mj_forward(m, d)
parts = []
for g in range(m.ngeom):
    if m.geom_group[g] != 2 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
    k = m.geom_dataid[g]; v0, nv, f0, nf = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]
    v = m.mesh_vert[v0:v0 + nv].astype(float); f = m.mesh_face[f0:f0 + nf]
    t = trimesh.Trimesh(v, f, process=True); v, f = np.asarray(t.vertices), np.asarray(t.faces)   # weld vertices first
    if len(f) > 6000:
        v, f = fast_simplification.simplify(v, f, target_reduction=1 - max(6000, len(f) * 0.35) / len(f))
    w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    parts.append(trimesh.Trimesh(w * 1000.0, f, process=False))
out = trimesh.util.concatenate(parts)
out.export(sys.argv[1]); print(len(parts), "meshes,", len(out.faces), "faces, bounds mm", out.bounds.round(1).tolist())

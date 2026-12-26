"""Print files for the pre-diet Juan: the solid hip, thigh and shin shells and the closed head cover, as they were
before the generative-design parts replaced them (commit ea8c9d9, Nov 2 2026). Read from git history, not from CAD.

    python scripts/model/export_pre_diet.py [--out hardware/stl_pre_diet]

Each mesh is the simulator's copy of the October CAD export (juan/assets/ at ea8c9d9~1): metres, placed where the
part sits on the robot. Here it is scaled to millimetres, its winding made outward (the right-leg "_mirrored"
copies come mirrored), and laid on its largest flat face (the face that touches a plane under the part with the
most area: for the clamshell halves, the split face), centred on the bed. The other parts (feet, soles, pelvis,
head tray and shelf, door, holders) are the current ones in hardware/stl/.
"""
import argparse
import pathlib
import struct
import subprocess

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
COMMIT = "ea8c9d9~1"          # the last commit with the solid shells
PARTS = {                     # juan/assets name -> print file name (hardware/stl/'s naming)
    "1a_hip_inboard": "1a_hip_inboard_pre_diet_LEFT", "1a_hip_inboard_mirrored": "R1a_hip_inboard_pre_diet_RIGHT",
    "1b_hip_outboard": "1b_hip_outboard_pre_diet_LEFT", "1b_hip_outboard_mirrored": "R1b_hip_outboard_pre_diet_RIGHT",
    "2a_thigh_inboard": "2a_thigh_inboard_pre_diet_LEFT", "2a_thigh_inboard_mirrored": "R2a_thigh_inboard_pre_diet_RIGHT",
    "2b_thigh_outboard": "2b_thigh_outboard_pre_diet_LEFT", "2b_thigh_outboard_mirrored": "R2b_thigh_outboard_pre_diet_RIGHT",
    "3a_shin_inboard": "3a_shin_inboard_pre_diet_LEFT", "3a_shin_inboard_mirrored": "R3a_shin_inboard_pre_diet_RIGHT",
    "3b_shin_outboard": "3b_shin_outboard_pre_diet_LEFT", "3b_shin_outboard_mirrored": "R3b_shin_outboard_pre_diet_RIGHT",
    "9_head_cover": "9_head_cover_pre_diet",
}
REC = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def read_stl(data):
    n = struct.unpack("<I", data[80:84])[0]
    return np.frombuffer(data[84:84 + 50 * n], dtype=REC)["v"].astype(np.float64)      # (n, 3, 3)


def write_stl(path, tri):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tri), dtype=REC)
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(b"juan pre-diet, mm".ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        f.write(rec.tobytes())


def signed_volume(tri):
    return np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6


DOWN = np.array([0.0, 0.0, -1.0])


def rotation_to(n, target=DOWN):
    """The rotation taking unit vector n onto target."""
    v, c = np.cross(n, target), float(n @ target)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def lay_flat(tri, tol=0.05):
    """Rotate so the largest face touching a supporting plane is down; returns (triangles, contact area mm^2)."""
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    cross = np.cross(e1, e2)
    area = np.linalg.norm(cross, axis=1) / 2
    normal = cross / np.maximum(2 * area[:, None], 1e-12)
    verts = tri.reshape(-1, 3)
    best, best_area = None, 0.0
    keys = np.round(normal, 3)
    for key in np.unique(keys[area > 0], axis=0):
        n = key / np.linalg.norm(key)
        same = np.all(keys == key, axis=1)
        reach = (verts @ n).max()                                   # the supporting plane with outward normal n
        on_plane = same & (np.abs(tri[:, 0] @ n - reach) < tol)
        a = area[on_plane].sum()
        if a > best_area:
            best, best_area = n, a
    out = tri @ rotation_to(best).T
    lo, hi = out.reshape(-1, 3).min(0), out.reshape(-1, 3).max(0)
    out -= np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return out, best_area


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "hardware" / "stl_pre_diet"))
    out = pathlib.Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for src, name in PARTS.items():
        data = subprocess.run(["git", "show", f"{COMMIT}:juan/assets/{src}.stl"], cwd=ROOT, capture_output=True,
                              check=True).stdout
        tri = read_stl(data) * 1000.0
        if signed_volume(tri) < 0:
            tri = tri[:, ::-1]                                      # mirrored copy: wind it outward again
        tri, contact = lay_flat(tri)
        write_stl(out / f"{name}.stl", tri)
        size = tri.reshape(-1, 3).max(0) - tri.reshape(-1, 3).min(0)
        print(f"{name}: {len(tri)} triangles, {size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm, "
              f"{signed_volume(tri) / 1000:.1f} cm3, on {contact:.0f} mm2")


if __name__ == "__main__":
    main()

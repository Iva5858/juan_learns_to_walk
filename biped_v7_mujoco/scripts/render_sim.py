"""Pictures of the MuJoCo model: standing (visual), the collision pieces, and a fall sequence."""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco
from PIL import Image, ImageDraw
D, OUT = sys.argv[1], sys.argv[2]
m = mujoco.MjModel.from_xml_path(f"{D}/scene.xml"); d = mujoco.MjData(m)
W, H = 900, 900
r = mujoco.Renderer(m, H, W)
def cam(az, el, dist=0.85, look=(0.0, 0.0, 0.19)):
    c = mujoco.MjvCamera(); c.azimuth, c.elevation, c.distance, c.lookat[:] = az, el, dist, look; return c
def shot(groups, az, el, label, dist=0.85, look=(0.0, 0.0, 0.19)):
    o = mujoco.MjvOption()
    for g in range(6): o.geomgroup[g] = 1 if g in groups else 0
    o.geomgroup[0] = 1                                   # floor
    r.update_scene(d, camera=cam(az, el, dist, look), scene_option=o)
    im = Image.fromarray(r.render()); ImageDraw.Draw(im).text((14, 12), label, fill=(255, 255, 255)); return im
mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id); mujoco.mj_forward(m, d)
row1 = [shot([2], 135, -15, "visual meshes (what you see)"), shot([3], 135, -15, "collision: 289 convex pieces fitted to the parts (orange)"),
        shot([2], 225, -10, "visual, from behind / left"), shot([3], 225, -10, "collision, from behind / left")]
# fall forward with the servos holding zero, then let it settle
k = m.key("stand").id; mujoco.mj_resetDataKeyframe(m, d, k)
q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.array([0, 1.0, 0]), np.radians(20)); d.qpos[3:7] = q
frames = []
for i in range(1000):
    mujoco.mj_step(m, d)
    if i in (0, 180, 300, 999): frames.append(shot([2, 3] if i == 999 else [2], 90, -8, f"fall forward t={i * 0.002:.2f}s" + (" (+collision)" if i == 999 else ""), 1.0, (0.1, 0.0, 0.15)))
canvas = Image.new("RGB", (W * 4, H * 2), "white")
for i, im in enumerate(row1): canvas.paste(im, (i * W, 0))
for i, im in enumerate(frames): canvas.paste(im, (i * W, H))
canvas = canvas.resize((W * 4 // 2, H * 2 // 2)); canvas.save(OUT); print("wrote", OUT)

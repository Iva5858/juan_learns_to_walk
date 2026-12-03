"""Where the model puts every part's weight: a dot at each part's centre of mass (parts_mass_properties.json), sized
by its mass and coloured by kind, on the see-through robot (biped_v7_mujoco/mjcf/rl_scene.xml) in its home crouch,
plus a black dot at each body's and a white one at the whole robot's centre of mass. To check them against the robot.

    mjpython scripts/model/show_parts.py          # MuJoCo's 3D viewer (macOS: mjpython; drag to turn, scroll to zoom)
    mjpython scripts/model/show_parts.py --distance 0.25 --height 0.37 --azimuth 90   # close on the head, from the left
Viewer: left drag turns, right drag (trackpad: two-finger click and drag) moves, scroll (trackpad: two fingers up/down)
zooms; without a working scroll, --distance sets how close the camera starts (m).
    python scripts/model/show_parts.py --png out/parts.png      # front, side and top pictures instead
"""
import argparse
import json

import mujoco
import mujoco.viewer
import numpy as np

from biped_rl.robots import PROJECT

SCENE = PROJECT / "biped_v7_mujoco" / "mjcf" / "rl_scene.xml"
PARTS = PROJECT / "biped_v7_mujoco" / "parts_mass_properties.json"
COLORS = {"battery": (0.9, 0.15, 0.15), "servo": (1.0, 0.55, 0.0), "electronics": (0.15, 0.45, 1.0),
          "printed": (0.55, 0.55, 0.55), "small": (0.2, 0.75, 0.3)}   # small: screws, horns, cables, plugs


def kind(p):
    n = p["name"].lower()
    if "battery" in n and "lead" not in n:
        return "battery"
    if p["bom_part"] == "HTD-35H servo":
        return "servo"
    if p["kind"] == "structure":
        return "printed"
    if p["mass_g"] >= 2.5 and not n.startswith(("cable", "connector")):
        return "electronics"
    return "small"


def build():
    d = json.loads(PARTS.read_text())
    spec = mujoco.MjSpec.from_file(str(SCENE))
    for g in spec.geoms:                                    # the robot see-through
        if g.rgba[3] > 0:
            g.rgba = [g.rgba[0], g.rgba[1], g.rgba[2], 0.15]
    names = {"torso": "body"}
    for p in d["parts"]:
        body = names.get(p["link"], p["link"] + "_link")
        origin = np.array(d["origin_mm"][p["link"]])
        pos = (np.array(p["com_mm"]) - origin) / 1000
        if p["link"] == "torso":                            # the model's torso frame sits on the floor under the hips
            pos[2] += origin[2] / 1000
        r = 0.0025 + 0.0022 * p["mass_g"] ** (1 / 3)
        spec.body(body).add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0], pos=pos, contype=0,
                                 conaffinity=0, rgba=[*COLORS[kind(p)], 1.0], group=1)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return model, data


def com_markers(model, data, scene):
    """Black dots: each body's centre of mass; white: the whole robot's."""
    def dot(pos, r, rgba):
        if scene.ngeom < scene.maxgeom:
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], pos,
                                np.eye(3).ravel(), np.array(rgba, np.float32))
            scene.ngeom += 1
    for b in range(1, model.nbody):
        dot(data.xipos[b], 0.006, [0, 0, 0, 1])
    dot(data.subtree_com[1], 0.01, [1, 1, 1, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--png", help="save front, side and top pictures here instead of opening the viewer")
    p.add_argument("--distance", type=float, default=0.45, help="camera distance, m (default 0.45; 0.2 = close up)")
    p.add_argument("--height", type=float, default=0.25, help="height the camera looks at, m (head ~0.37, hips ~0.25)")
    p.add_argument("--azimuth", type=float, default=135, help="camera direction, deg (180 front, 90 left side, 0 back)")
    p.add_argument("--elevation", type=float, default=-15, help="camera tilt, deg (-89 = from above)")
    a = p.parse_args()
    model, data = build()
    print("dots: red batteries, orange servos, blue electronics (Pi, regulator, debug board, camera, IMU), grey "
          "printed parts, green screws/horns/cables; black = each body's centre of mass, white = the robot's")
    if not a.png:
        with mujoco.viewer.launch_passive(model, data) as v:
            v.cam.lookat[:] = [data.subtree_com[1][0], 0, a.height]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = a.distance, a.azimuth, a.elevation
            while v.is_running():
                with v.lock():
                    v.user_scn.ngeom = 0
                    com_markers(model, data, v.user_scn)
                v.sync()
        return
    from PIL import Image, ImageDraw
    r = mujoco.Renderer(model, height=720, width=540)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [data.subtree_com[1][0], 0, 0.21]
    cam.distance = 0.6
    views = []
    for title, az, el in (("front", 180, -5), ("side (left)", 90, -5), ("top", 180, -89)):
        cam.azimuth, cam.elevation = az, el
        r.update_scene(data, cam)
        com_markers(model, data, r.scene)
        img = Image.fromarray(r.render())
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), title, fill=(0, 0, 0))
        views.append(img)
    sheet = Image.new("RGB", (540 * 3, 720 + 30), "white")
    for i, img in enumerate(views):
        sheet.paste(img, (540 * i, 30))
    draw = ImageDraw.Draw(sheet)
    x = 10
    for k, c in COLORS.items():
        draw.ellipse((x, 9, x + 12, 21), fill=tuple(int(255 * v) for v in c))
        draw.text((x + 16, 9), k, fill=(0, 0, 0))
        x += 110
    draw.text((x, 9), "black: each body's centre of mass   white: the robot's", fill=(0, 0, 0))
    sheet.save(a.png)
    print(f"saved {a.png}")


if __name__ == "__main__":
    main()

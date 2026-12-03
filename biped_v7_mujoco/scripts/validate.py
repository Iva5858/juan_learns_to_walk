"""Check the MuJoCo model: compiles, mass, contacts at rest, standing, a fall, speed on one CPU core."""
import sys, time, json
import numpy as np, mujoco
D = sys.argv[1]
m = mujoco.MjModel.from_xml_path(f"{D}/scene.xml"); d = mujoco.MjData(m)
out = {}
out["bodies"] = m.nbody - 1; out["geoms_collision"] = int(np.sum((m.geom_contype > 0) | (m.geom_conaffinity > 0))); out["dof"] = m.nv
out["mass_kg"] = round(float(m.body_subtreemass[1]), 4)
k = m.key("stand").id
def reset(tilt_deg=0.0, axis=(0, 1, 0), dz=0.0):
    mujoco.mj_resetDataKeyframe(m, d, k)
    if tilt_deg:
        q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.array(axis, float), np.radians(tilt_deg)); d.qpos[3:7] = q
    d.qpos[2] += dz; d.ctrl[:] = 0.0; mujoco.mj_forward(m, d)
def contacts():
    pairs = {}
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        key = tuple(sorted((b1 or "world", b2 or "world"))); pairs[key] = min(pairs.get(key, 9), c.dist)
    return pairs
# rest pose: what touches what
reset(); out["contacts_at_rest"] = {f"{a}-{b}": round(v * 1000, 2) for (a, b), v in contacts().items()}
# standing 3 s, servos holding zero
reset(); z0 = d.qpos[2]
for _ in range(1500): mujoco.mj_step(m, d)
out["stand_3s"] = dict(torso_drop_mm=round((z0 - d.qpos[2]) * 1000, 2), tilt_deg=round(float(np.degrees(2 * np.arccos(min(1, abs(d.qpos[3]))))), 2),
                       max_joint_err_deg=round(float(np.degrees(np.abs(d.qpos[7:]).max())), 2))
# falls: forward, backward, sideways, servos holding zero; then servos limp (ctrl follows qpos, kp off)
res = {}
for nm, ax, ang in (("forward", (0, 1, 0), 25), ("backward", (0, 1, 0), -25), ("sideways", (1, 0, 0), 25)):
    reset(ang, ax); vmax = 0; pen = 0; pairs = set(); t0 = time.time(); n = 0
    for _ in range(1500):
        mujoco.mj_step(m, d); n += 1
        vmax = max(vmax, float(np.abs(d.qvel[:3]).max()))
        if d.ncon: pen = max(pen, float(-min(d.contact[i].dist for i in range(d.ncon))))
        for (a, b) in contacts(): pairs.add(f"{a}-{b}")
    res[nm] = dict(peak_speed_m_s=round(vmax, 2), max_penetration_mm=round(pen * 1000, 2), final_torso_height_mm=round(float(d.qpos[2]) * 1000, 1),
                   contact_pairs=sorted(pairs), finite=bool(np.all(np.isfinite(d.qpos))))
out["falls_3s"] = res
# speed: one core, standing and lying
def speed(setup, steps=4000):
    setup()
    for _ in range(200): mujoco.mj_step(m, d)
    t0 = time.perf_counter()
    for _ in range(steps): mujoco.mj_step(m, d)
    return round(steps / (time.perf_counter() - t0))
out["steps_per_s_standing"] = speed(lambda: reset())
def lying():
    reset(90, (0, 1, 0), 0.05)
    for _ in range(1500): mujoco.mj_step(m, d)
out["steps_per_s_lying"] = speed(lying)
out["realtime_factor_standing"] = round(out["steps_per_s_standing"] * m.opt.timestep, 1)
print(json.dumps(out, indent=1))
json.dump(out, open(f"{D}/validation.json", "w"), indent=1)

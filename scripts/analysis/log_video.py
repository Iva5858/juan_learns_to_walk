"""A robot walk log (robot/logs/*.npz) as a video: the robot's own motion replayed on the model (left) beside its
motor angles, tilt and command (right), a cursor moving through the plots in step.

The replay is kinematic, from the log alone: the joints are the measured servo angles, the torso's tilt and heading
the IMU's (gravity, yaw), the lower foot on the floor. The log has no position, so the model walks in place (as on a
treadmill): estimating the position from the legs gave nonsense (-5 to +0.6 cm/s for a walk measured at ~18 cm/s;
no foot-contact sensors to tell which foot is planted). Measure speed with a tape and a video instead.

    python scripts/analysis/log_video.py robot/logs/<log>.npz                    # -> out/videos/<log>.mp4
    python scripts/analysis/log_video.py <log> --from 20 --to 45 --out out/walk.mp4
    python scripts/analysis/log_video.py <log> --png out/angles.png             # the plots only, as a picture

Needs matplotlib (uv sync --extra plots) and OpenCV (the vision extra) for the video file.
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from biped_rl.robots import PROJECT

MODEL = PROJECT / "biped_v7_mujoco" / "mjcf" / "rl_scene.xml"
FPS = 25
W_SIM, W_PLOT, H = 640, 960, 720
LEG_COLORS = {"hip_roll": "#7a5195", "hip_pitch": "#ef5675", "knee": "#ffa600", "ankle": "#003f5c"}


def load(path, t0, t1):
    d = np.load(path, allow_pickle=True)
    t = d["t"] - d["t"][0]
    keep = (t >= t0) & (t <= (t1 if t1 is not None else t[-1]))
    g = d["gravity"][keep]
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    return {"t": t[keep], "q": d["q"][keep], "target": d["target"][keep], "joints": [str(j) for j in d["joints"]],
            "command": d["command"][keep], "yaw": np.unwrap(d["yaw"][keep]), "status": str(d["status"]),
            "roll": np.arctan2(-g[:, 1], -g[:, 2]), "pitch": np.arcsin(np.clip(g[:, 0], -1, 1)),
            "name": Path(path).stem}


def quat(roll, pitch, yaw):
    """Torso orientation R = Rz(yaw) Ry(pitch) Rx(roll), as MuJoCo's (w, x, y, z)."""
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([roll, pitch, yaw]), "XYZ")
    return q


class Replay:
    """Poses the model from the log: joints, IMU tilt and heading, the lower foot on the floor; in place."""

    def __init__(self, joints):
        self.m = mujoco.MjModel.from_xml_path(str(MODEL))
        self.d = mujoco.MjData(self.m)
        self.adr = [self.m.jnt_qposadr[self.m.joint(n).id] for n in joints]
        self.feet = [self.m.body(f"{s}_foot_link").id for s in ("left", "right")]
        self.foot_pts = [self._points(b) for b in self.feet]

    def _points(self, body):
        m, pts = self.m, []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == body and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g]:
                a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, m.geom_quat[g])
                pts.append(m.geom_pos[g] + m.mesh_vert[a:a + n] @ R.reshape(3, 3).T)
        return np.concatenate(pts)

    def _soles(self):
        d = self.d
        return [d.xpos[b] + p @ d.xmat[b].reshape(3, 3).T for b, p in zip(self.feet, self.foot_pts)]

    def pose(self, q, roll, pitch, yaw):
        d = self.d
        d.qpos[:] = 0
        d.qpos[self.adr] = q
        d.qpos[3:7] = quat(roll, pitch, yaw)
        mujoco.mj_kinematics(self.m, d)
        d.qpos[2] = -min(s[:, 2].min() for s in self._soles())   # the lower foot on the floor
        mujoco.mj_kinematics(self.m, d)


def plots(L):
    """The figure (RGB array) and a function: time -> cursor x in pixels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, deg = L["t"], np.degrees
    fig, ax = plt.subplots(4, 1, figsize=(W_PLOT / 100, H / 100), dpi=100, sharex=True,
                           gridspec_kw={"height_ratios": [3, 3, 1.6, 1.6]})
    for row, side in enumerate(("left", "right")):
        for k, c in LEG_COLORS.items():
            j = L["joints"].index(f"{side}_{k}")
            ax[row].plot(t, deg(L["q"][:, j]), color=c, lw=1.3, label=k.replace("_", " "))
            ax[row].plot(t, deg(L["target"][:, j]), color=c, lw=0.8, ls="--", alpha=0.6)
        ax[row].set_ylabel(f"{side} leg (deg)")
        ax[row].grid(alpha=0.3)
    ax[0].legend(loc="upper left", ncol=4, fontsize=8, title="solid: measured   dashed: commanded", title_fontsize=8)
    ax[2].plot(t, deg(L["roll"]), color="#2f4b7c", lw=1.2, label="roll (+ = right side down)")
    ax[2].plot(t, deg(L["pitch"]), color="#d45087", lw=1.2, label="pitch (+ = leaning forward)")
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_ylabel("tilt (deg)")
    ax[2].legend(loc="lower left", ncol=2, fontsize=8)
    ax[2].grid(alpha=0.3)
    ax[3].plot(t, L["command"][:, 0] * 100, color="k", lw=1.3, label="forward command (cm/s)")
    ax[3].plot(t, np.degrees(L["command"][:, 2]), color="#ff7c43", lw=1.3, label="turn command (deg/s)")
    ax[3].set_ylabel("command")
    ax[3].set_xlabel("time (s)")
    ax[3].legend(loc="upper left", ncol=2, fontsize=8)
    ax[3].grid(alpha=0.3)
    fig.suptitle(f"{L['name']}   ({L['status']})", fontsize=9)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    x0, x1 = ax[3].get_xlim()
    bb = ax[3].get_window_extent()
    to_px = lambda tt: int(bb.x0 + (tt - x0) / (x1 - x0) * bb.width)
    plt.close(fig)
    return img, to_px


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("log")
    p.add_argument("--from", dest="t0", type=float, default=0.0, help="start, s into the log")
    p.add_argument("--to", dest="t1", type=float, help="end, s into the log")
    p.add_argument("--out", help="video file (default out/videos/<log>.mp4)")
    p.add_argument("--png", help="save the plots as a picture instead of a video")
    a = p.parse_args()
    import cv2
    L = load(a.log, a.t0, a.t1)
    yaw0 = L["yaw"][0]
    plot, to_px = plots(L)
    if a.png:
        cv2.imwrite(a.png, cv2.cvtColor(plot, cv2.COLOR_RGB2BGR))
        print(f"saved {a.png}")
        return
    out = Path(a.out or PROJECT / "out" / "videos" / f"{L['name']}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W_SIM + W_PLOT, H))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W_SIM + W_PLOT, H))
    rep = Replay(L["joints"])
    renderer = mujoco.Renderer(rep.m, height=H, width=W_SIM)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 0.9, -12, 135
    t, frame_t = L["t"], L["t"][0]
    i = 0
    while frame_t <= t[-1]:
        while i + 1 < len(t) and t[i + 1] <= frame_t:
            i += 1
            rep.pose(L["q"][i], L["roll"][i], L["pitch"][i], L["yaw"][i] - yaw0)
        if i == 0:
            rep.pose(L["q"][0], L["roll"][0], L["pitch"][0], L["yaw"][0] - yaw0)
        cam.lookat[:] = [0, 0, 0.2]
        renderer.update_scene(rep.d, cam)
        sim = renderer.render().copy()
        c = L["command"][i]
        for k, text in enumerate((f"t = {t[i]:5.1f} s", f"command: fwd {c[0]:.2f} m/s  turn {c[2]:+.2f} rad/s",
                                  "replayed from the robot's log")):
            cv2.putText(sim, text, (14, 30 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        right = plot.copy()
        x = to_px(t[i])
        cv2.line(right, (x, 0), (x, H), (220, 30, 30), 2)
        frame = np.hstack([sim, cv2.resize(right, (W_PLOT, H))])
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        frame_t += 1.0 / FPS
    writer.release()
    print(f"saved {out}  ({t[-1] - t[0]:.1f} s)")


if __name__ == "__main__":
    main()

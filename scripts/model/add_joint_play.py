"""Joint play (free gap between a servo's output and its link) for the biped_v7 model, as MuJoCo models it:
a second, passive hinge on the same axis right after each servo joint, limited to +-half the gap.

The servo joint (actuated) is the servo's output shaft: what the servo's own sensor reports and the policy reads.
The play joint lets the link swing freely inside the gap until it hits a limit (no restoring torque inside it),
and keeps its position between steps: the play has memory, as on the robot. The servo joint's armature is the
rotor's inertia; the link's inertia acts on servo + play together.

Gaps: measured on the robot 2026-12-02 (phone inclinometer, servos on, rocking each segment with the one below
held): full free travel in degrees. Randomize them per episode with RandomizationConfig.joint_play_scale.

    python scripts/model/add_joint_play.py        # writes biped_v7_mujoco/mjcf/rl_robot_play.xml, rl_scene_play.xml
"""
import re
from pathlib import Path

MJCF = Path(__file__).resolve().parents[2] / "biped_v7_mujoco/mjcf"
GAP_DEG = {   # full free travel, deg
    "left_hip_roll": 6.0, "left_hip_pitch": 4.0, "left_knee": 7.0, "left_ankle": 4.0,
    "right_hip_roll": 5.0, "right_hip_pitch": 4.0, "right_knee": 6.0, "right_ankle": 3.0,
}
# Inside the gap the link only meets friction in the horn and bracket: small. At the limit, a stiff contact
# that gives a little (printed brackets): 0.01 s. Stiffer (0.004) made every gap closing a >4x body-weight landing;
# softer (0.02+) let the crouch sink over. At 0.01 the home crouch leans 9-11 deg back, as measured on the robot (8).
PLAY_ATTRS = 'damping="0.005" armature="0" frictionloss="0.005" solreflimit="0.01 1"'


def add_play(robot_xml, gaps=GAP_DEG):
    """robot_xml with a play joint after each servo joint in `gaps`, and the home keyframe extended to match."""
    import math
    out = robot_xml
    for name, gap in gaps.items():
        pat = re.compile(r'(\n(\s*)<joint name="' + name + r'" axis="([^"]+)"[^>]*/>)')
        m = pat.search(out)
        if m is None:
            raise ValueError(f"joint {name} not found")
        half = math.radians(gap) / 2
        play = f'\n{m.group(2)}<joint name="{name}_play" axis="{m.group(3)}" range="{-half:.6f} {half:.6f}" {PLAY_ATTRS} />'
        out = out[:m.end()] + play + out[m.end():]
    # qpos order is the joints' order in the file: each servo joint is followed by its play joint.
    joints = re.findall(r'<joint name="([^"]+)"', out)
    key = re.search(r'<key name="home" qpos="([^"]+)"', out)
    vals = key.group(1).split()
    servo_vals = iter(vals[7:])
    new = vals[:7] + ["0" if j.endswith("_play") else next(servo_vals) for j in joints]
    return out[:key.start(1)] + " ".join(new) + out[key.end(1):]


def main():
    robot = add_play((MJCF / "rl_robot.xml").read_text())
    (MJCF / "rl_robot_play.xml").write_text(robot)
    scene = (MJCF / "rl_scene.xml").read_text().replace('file="rl_robot.xml"', 'file="rl_robot_play.xml"')
    scene = scene.replace('model="juan_v7 scene"', 'model="juan_v7 scene, joint play"')
    (MJCF / "rl_scene_play.xml").write_text(scene)
    print(f"wrote {MJCF / 'rl_robot_play.xml'} and rl_scene_play.xml ({len(GAP_DEG)} play joints)")


if __name__ == "__main__":
    main()

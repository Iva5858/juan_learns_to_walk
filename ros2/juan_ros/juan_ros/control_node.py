"""juan_control: Juan's robot program as a ROS 2 node, in place of `python3 -m robot.dashboard`.

One process owns the servo buses, the IMU, the safety rules (temperature locks, joint-limit clamping, tilt stop, link
timeouts) and the 50 Hz walking-policy loop: the robot's own code (robot/body.py, walker.py, personality.py), imported
unchanged, so the timing the policies were trained and checked for is unchanged too. The camera can run in its own
node (camera:=node) and the speaker in its own (voice:=node), the defaults of robot.launch.py: a camera or audio
crash or stall then can't touch the walking.
The web dashboard is still there (web_port, default 8000), served from this process on the same robot object.

Publishes:   /joint_states (sensor_msgs/JointState, rad)   /imu/data (sensor_msgs/Imu)   /juan/status (String, JSON)
             /diagnostics (diagnostic_msgs/DiagnosticArray: servos, IMU, Pi, walker)   /juan/action_result (String)
Subscribes:  /cmd_vel (geometry_msgs/Twist)   /juan/gesture /juan/say (String)   /juan/action (String: JSON
             {"name": "<robot/actions.py action>", "params": {...}}, any action the dashboard has)
             /camera/image/compressed (sensor_msgs/CompressedImage, with camera:=node)
             /juan/voice/state (String, with voice:=node; requests go out on /juan/voice/request)
Services:    std_srvs/Trigger: /juan/boot /juan/start_walking /juan/stop_walking /juan/get_up /juan/relax /juan/stop_all
             std_srvs/SetBool: /juan/follow /juan/faces /juan/emotions /juan/playful /juan/listen

    ros2 run juan_ros juan_control --ros-args -p hardware:=fake            # anywhere: stand-in hardware
    ros2 run juan_ros juan_control --ros-args -p hardware:=sim             # a computer with MuJoCo
    ros2 launch juan_ros robot.launch.py                                   # on the Pi: control + camera nodes
"""
import json
import threading
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Twist
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Imu, JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from juan_ros import core
from juan_ros.convert import CommandLimiter, quaternion_rpy, roll_pitch

TOGGLES = ("follow", "faces", "emotions", "playful", "listen")   # dashboard actions with on=bool


class JuanControl(Node):
    def __init__(self):
        super().__init__("juan_control")
        p = lambda name, default: self.declare_parameter(name, default).value
        core.add_repo(p("repo", "") or None)
        self.camera_mode = p("camera", "local")             # local: the hardware's own; node: from juan_camera
        self.remote_camera = core.RemoteCamera() if self.camera_mode == "node" else None
        self.hardware = p("hardware", "real")
        self.robot = core.build_robot(self.hardware, p("physics", "measured"), p("seed", 0), self.remote_camera)
        self.voice_mode = p("voice", "local")               # local: this process plays sounds; node: juan_voice does
        if self.voice_mode == "node":
            voice_pub = self.create_publisher(String, "juan/voice/request", 10)
            self.remote_voice = core.RemoteVoice(lambda text: voice_pub.publish(String(data=text)))
            core.use_remote_voice(self.robot, self.remote_voice)
            self.create_subscription(String, "juan/voice/state", lambda m: self.remote_voice.update(m.data), 10)
        self.frame_id = p("frame_id", "base_link")
        self.getup_policy = p("getup_policy", "")
        self.walk_policy = p("walk_policy", "")
        self.gate = core.CmdVelGate(CommandLimiter(p("max_vx", 0.4), p("max_back", 0.15), p("max_vy", 0.15),
                                                   p("max_wz", 0.6)), timeout=p("cmd_timeout", 0.5))

        # Actions (boot, starting a policy, a gesture) can take seconds: they run in their own threads, so the state
        # keeps publishing and /cmd_vel keeps flowing meanwhile (the robot's code is thread-safe: the web dashboard
        # calls it from many threads too).
        acts = ReentrantCallbackGroup()
        self.publish_group = MutuallyExclusiveCallbackGroup()
        self.joints_pub = self.create_publisher(JointState, "joint_states", 10)
        self.imu_pub = self.create_publisher(Imu, "imu/data", 10)
        self.status_pub = self.create_publisher(String, "juan/status", 10)
        self.diag_pub = self.create_publisher(DiagnosticArray, "diagnostics", 10)
        self.result_pub = self.create_publisher(String, "juan/action_result", 10)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd_vel, 10)
        self.create_subscription(String, "juan/gesture", lambda m: self.act("gesture", name=m.data), 10, callback_group=acts)
        self.create_subscription(String, "juan/say", lambda m: self.act("say", text=m.data), 10, callback_group=acts)
        self.create_subscription(String, "juan/action", self.on_action, 10, callback_group=acts)
        if self.remote_camera is not None:
            self.create_subscription(CompressedImage, "camera/image/compressed",
                                     lambda m: self.remote_camera.push(m.data), 2)

        for name, action, params in (("boot", "boot", {}), ("stop_walking", "policy/stop", {"why": "ros"}),
                                     ("relax", "relax", {}), ("stop_all", "stop", {})):
            self.create_service(Trigger, f"juan/{name}", self.trigger_cb(action, params), callback_group=acts)
        self.create_service(Trigger, "juan/start_walking", self.start_walking, callback_group=acts)
        self.create_service(Trigger, "juan/get_up", self.get_up, callback_group=acts)
        for t in TOGGLES:
            self.create_service(SetBool, f"juan/{t}", self.toggle_cb(t), callback_group=acts)

        self.last_tick = time.monotonic()
        self.create_timer(1.0 / p("rate_hz", 20.0), self.publish_fast, callback_group=self.publish_group)
        self.create_timer(0.1, self.drive, callback_group=MutuallyExclusiveCallbackGroup())
        self.create_timer(1.0, self.publish_diagnostics, callback_group=self.publish_group)

        self.server = None
        port = p("web_port", 8000)
        if port:
            self.start_dashboard(port)
        self.get_logger().info(f"Juan on {self.hardware} hardware, camera {self.camera_mode}, voice {self.voice_mode}"
                               + (f", dashboard on port {port}" if port else ""))

    # ---- the web dashboard, on this same robot ----
    def start_dashboard(self, port):
        from robot import dashboard
        dashboard.robot = self.robot
        self.server = dashboard.serve(port)
        dashboard.attach_exit(self.robot, self.server)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    # ---- actions ----
    def act(self, action, **params):
        ok, result = core.run_action(self.robot, action, params)
        if not ok:
            self.get_logger().warn(f"{action}: {result}")
        return ok, result

    def on_action(self, msg):
        try:
            req = json.loads(msg.data)
            ok, result = self.act(req["name"], **(req.get("params") or {}))
        except (ValueError, KeyError, TypeError) as e:
            ok, result = False, f"bad request {msg.data!r}: {e}"
        self.result_pub.publish(String(data=json.dumps({"ok": ok, "result": result}, default=str)))

    def trigger_cb(self, action, params):
        def cb(req, res):
            ok, result = self.act(action, **params)
            res.success, res.message = ok, "ok" if ok else str(result)
            return res
        return cb

    def toggle_cb(self, action):
        def cb(req, res):
            ok, result = self.act(action, on=bool(req.data))
            res.success, res.message = ok, "ok" if ok else str(result)
            return res
        return cb

    def roles(self):
        from pathlib import Path

        from robot import dashboard
        path = Path(dashboard.HERE) / "policies" / "roles.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def start_walking(self, req, res):
        name = self.walk_policy or (self.robot.state().get("walker") or {}).get("default") or self.roles().get("walk")
        return self.trigger_cb("policy/start", {"name": name})(req, res)

    def get_up(self, req, res):
        roles = self.roles()
        return self.trigger_cb("policy/getup", {"getup": self.getup_policy or roles.get("getup"),
                                                "walker": self.walk_policy or roles.get("walk")})(req, res)

    # ---- walking commands ----
    def on_cmd_vel(self, msg):
        self.gate.command(msg.linear.x, msg.linear.y, msg.angular.z)

    def drive(self):
        now = time.monotonic()
        dt, self.last_tick = now - self.last_tick, now
        cmd = self.gate.tick(dt, self.robot.walker.running)
        if cmd is not None:
            err = self.robot.walker.set_command(*cmd, source="ros")
            if err:
                self.get_logger().warn(f"cmd_vel: {err}", throttle_duration_sec=5.0)

    # ---- state out ----
    def publish_fast(self):
        stamp = self.get_clock().now().to_msg()
        names, pos = core.joint_state(self.robot)
        js = JointState()
        js.header.stamp, js.name, js.position = stamp, names, pos
        self.joints_pub.publish(js)
        st = core.imu_reading(self.robot)
        if st is not None:
            roll, pitch = roll_pitch(st["gravity"])
            q = quaternion_rpy(roll, pitch, st.get("yaw") or 0.0)
            imu = Imu()
            imu.header.stamp, imu.header.frame_id = stamp, self.frame_id
            imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = q
            gx, gy, gz = (float(v) for v in st.get("gyro") or (0.0, 0.0, 0.0))
            imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = gx, gy, gz
            imu.linear_acceleration_covariance[0] = -1.0          # not provided
            self.imu_pub.publish(imu)
        self.status_pub.publish(String(data=core.status_json(self.robot)))

    def publish_diagnostics(self):
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        for name, level, message, values in core.diagnostics(self.robot):
            arr.status.append(DiagnosticStatus(level=bytes([level]), name=name, message=message, hardware_id="juan",
                                               values=[KeyValue(key=k, value=str(v)) for k, v in values.items()]))
        self.diag_pub.publish(arr)

    def shutdown(self):
        """As the dashboard's Ctrl+C: squat, then relax (relax at once if that fails)."""
        try:
            self.robot.shutdown()
        except Exception:
            self.robot.relax()
        if self.server is not None:
            self.server.shutdown()


def main():
    rclpy.init()
    node = JuanControl()
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

"""juan_bridge: Juan's dashboard as a ROS 2 node. Runs on the Pi or on any computer that can reach the dashboard;
the robot's own program (python3 -m robot.dashboard) is unchanged and keeps every safety rule.

Publishes (at rate_hz):
  /joint_states   sensor_msgs/JointState   the 8 joints [rad], names as in robot/joints.py
  /imu/data       sensor_msgs/Imu          orientation (roll/pitch from gravity, yaw integrated), angular velocity
  /juan/status    std_msgs/String          JSON: mode, walker (running, policy, command, ...), gesture, message, temps
Subscribes:
  /cmd_vel        geometry_msgs/Twist      linear.x forward m/s, linear.y sideways m/s (+ left), angular.z turn rad/s
                                           (+ left); clamped and eased (convert.CommandLimiter); no message for
                                           cmd_timeout s -> a zero command
  /juan/gesture   std_msgs/String          a gesture name (robot/gestures.py)
  /juan/say       std_msgs/String          text to speak
Services (std_srvs/Trigger):
  /juan/start_walking   start the walking policy (parameter `policy`, default: the dashboard's walk role)
  /juan/stop_walking    stop the policy (the servos hold)
  /juan/stop_all        stop everything
While running it sends the dashboard a heartbeat, so the walker doesn't stop for a lost link; stop this node and the
dashboard's own timeouts stop the robot (stand after 2 s, stop after 6 s).

    ros2 run juan_ros juan_bridge --ros-args -p dashboard_url:=http://<your-pi>.local:8000
"""
import json
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger

from juan_ros.convert import CommandLimiter, imu_orientation, joint_positions
from juan_ros.dashboard_client import DashboardClient, DashboardError


class JuanBridge(Node):
    def __init__(self):
        super().__init__("juan_bridge")
        p = lambda name, default: self.declare_parameter(name, default).value
        self.client = DashboardClient(p("dashboard_url", "http://localhost:8000"), timeout=p("http_timeout", 0.5))
        self.policy = p("policy", "")
        self.cmd_timeout = p("cmd_timeout", 0.5)
        self.limiter = CommandLimiter(p("max_vx", 0.4), p("max_back", 0.15), p("max_vy", 0.15), p("max_wz", 0.6))
        self.frame_id = p("frame_id", "base_link")
        rate = p("rate_hz", 10.0)

        self.joints_pub = self.create_publisher(JointState, "joint_states", 10)
        self.imu_pub = self.create_publisher(Imu, "imu/data", 10)
        self.status_pub = self.create_publisher(String, "juan/status", 10)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd_vel, 10)
        self.create_subscription(String, "juan/gesture", lambda m: self.act("gesture", name=m.data), 10)
        self.create_subscription(String, "juan/say", lambda m: self.act("say", text=m.data), 10)
        self.create_service(Trigger, "juan/start_walking", self.start_walking)
        self.create_service(Trigger, "juan/stop_walking", lambda req, res: self.trigger(res, "policy/stop", why="ros"))
        self.create_service(Trigger, "juan/stop_all", lambda req, res: self.trigger(res, "stop"))

        self.wanted = (0.0, 0.0, 0.0)
        self.last_cmd = None          # monotonic time of the last /cmd_vel
        self.sent_zero = True
        self.last_tick = time.monotonic()
        self.walking = False
        self.create_timer(1.0 / rate, self.poll)
        self.create_timer(0.1, self.drive)
        self.create_timer(1.0, lambda: self.act("heartbeat", quiet=True))
        self.get_logger().info(f"bridging {self.client.url}")

    # ---- dashboard calls ----
    def act(self, action, quiet=False, **params):
        try:
            err = self.client.act(action, **params)
        except DashboardError as e:
            err = str(e)
        if err and not quiet:
            self.get_logger().warn(f"{action}: {err}")
        return err

    def trigger(self, res, action, **params):
        err = self.act(action, **params)
        res.success, res.message = err is None, err or "ok"
        return res

    def start_walking(self, req, res):
        name = self.policy
        if not name:
            try:
                name = self.client.state().get("walker", {}).get("default") or ""
            except DashboardError as e:
                res.success, res.message = False, str(e)
                return res
        return self.trigger(res, "policy/start", name=name)

    # ---- state out ----
    def poll(self):
        try:
            s = self.client.state()
        except DashboardError as e:
            self.get_logger().warn(str(e), throttle_duration_sec=5.0)
            return
        now = self.get_clock().now().to_msg()
        names, pos = joint_positions(s)
        js = JointState()
        js.header.stamp, js.name, js.position = now, names, pos
        self.joints_pub.publish(js)
        o = imu_orientation(s)
        if o is not None:
            (qx, qy, qz, qw), (wx, wy, wz) = o
            imu = Imu()
            imu.header.stamp, imu.header.frame_id = now, self.frame_id
            imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = qx, qy, qz, qw
            imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = float(wx), float(wy), float(wz)
            imu.linear_acceleration_covariance[0] = -1.0   # not provided
            self.imu_pub.publish(imu)
        w = s.get("walker") or {}
        self.walking = bool(w.get("running"))
        status = {"mode": s.get("mode"), "message": s.get("message"), "gesture": s.get("gesture"),
                  "walker": {k: w.get(k) for k in ("running", "status", "policy", "command", "command_source",
                                                   "steer_owner", "phase", "link_s")},
                  "hot": s.get("hot"), "pi_temp": (s.get("pi") or {}).get("temp")}
        self.status_pub.publish(String(data=json.dumps(status)))

    # ---- commands in ----
    def on_cmd_vel(self, msg):
        self.wanted = (msg.linear.x, msg.linear.y, msg.angular.z)
        self.last_cmd = time.monotonic()

    def drive(self):
        now = time.monotonic()
        dt, self.last_tick = now - self.last_tick, now
        if self.last_cmd is None or now - self.last_cmd > self.cmd_timeout:
            self.wanted = (0.0, 0.0, 0.0)
        vx, vy, wz = self.limiter(*self.wanted, dt)
        if not self.walking:
            self.limiter.vx = 0.0
            return
        idle = vx == 0.0 and vy == 0.0 and wz == 0.0
        if idle and self.sent_zero:
            return            # nothing to say: leave the dashboard page free to steer
        self.act("policy/cmd", quiet=True, vx=vx, vy=vy, wz=wz, source="ros")
        self.sent_zero = idle


def main():
    rclpy.init()
    node = JuanBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

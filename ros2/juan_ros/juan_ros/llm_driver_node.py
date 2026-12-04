"""juan_llm_driver: drive Juan in plain language with a language model running on your own computer.

  /juan/instruction  std_msgs/String  in:  "walk forward a bit, then turn left and wave"
  /juan/llm_reply    std_msgs/String  out: JSON {"say", "steps", "problems"} for each instruction
  /cmd_vel, /juan/gesture, /juan/say  out: the plan, step by step (to juan_bridge)
  /juan/status       std_msgs/String  in:  from juan_bridge (is the walker running, is a gesture playing)

The model's answer goes through plan.parse_plan(): a fixed menu of steps, speeds clamped to the robot's tested
ranges, at most 8 steps of at most 8 s. A new instruction cancels the plan being carried out; "stop" (or "halt",
"freeze") stops at once without asking the model. Walking steps need the walking policy running (start it on the
dashboard, or `ros2 service call /juan/start_walking std_srvs/srv/Trigger`; with auto_start:=true this node does it).
Gestures play only with the policy stopped: a gesture step stops it first (the servos hold), and a later walking
step starts it again only with auto_start:=true.

    ollama pull qwen2.5:7b && ollama serve
    ros2 run juan_ros juan_llm_driver --ros-args -p model:=qwen2.5:7b
    ros2 topic pub --once /juan/instruction std_msgs/msg/String "{data: 'take a few steps forward and bow'}"
"""
import json
import threading
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from juan_ros.dashboard_client import DashboardClient, DashboardError
from juan_ros.llm import LocalLLM
from juan_ros.plan import parse_plan, system_prompt

STOP_WORDS = ("stop", "halt", "freeze")


class LLMDriver(Node):
    def __init__(self):
        super().__init__("juan_llm_driver")
        p = lambda name, default: self.declare_parameter(name, default).value
        self.llm = LocalLLM(p("api", "ollama"), p("llm_url", "http://localhost:11434"), p("model", "qwen2.5:7b"),
                            timeout=p("llm_timeout", 60.0))
        self.dashboard = DashboardClient(p("dashboard_url", "http://localhost:8000"))
        self.auto_start = p("auto_start", False)
        self.gestures = [g for g in p("gestures", [""]) if g]    # empty: the dashboard's own list

        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.gesture_pub = self.create_publisher(String, "juan/gesture", 10)
        self.say_pub = self.create_publisher(String, "juan/say", 10)
        self.reply_pub = self.create_publisher(String, "juan/llm_reply", 10)
        self.create_subscription(String, "juan/instruction", self.on_instruction, 10)
        self.create_subscription(String, "juan/status", self.on_status, 10)
        self.start_client = self.create_client(Trigger, "juan/start_walking")
        self.stop_client = self.create_client(Trigger, "juan/stop_walking")
        self.status = {}
        self.cancel = threading.Event()
        self.worker = None
        self.get_logger().info(f"{self.llm.api} model {self.llm.model} at {self.llm.url}")

    def on_status(self, msg):
        try:
            self.status = json.loads(msg.data)
        except ValueError:
            pass

    def gesture_names(self):
        if self.gestures:
            return self.gestures
        try:
            return [g["name"] for g in self.dashboard.state().get("personality", {}).get("gestures", [])]
        except (DashboardError, TypeError, KeyError):
            return []

    def on_instruction(self, msg):
        text = msg.data.strip()
        self.cancel.set()                           # whatever was running stops
        if self.worker is not None:
            self.worker.join(timeout=2.0)
        self.halt()
        if not text or text.lower().strip(" .!") in STOP_WORDS:
            self.reply_pub.publish(String(data=json.dumps({"say": "Stopped.", "steps": [], "problems": []})))
            return
        self.cancel = threading.Event()
        self.worker = threading.Thread(target=self.run, args=(text, self.cancel), daemon=True)
        self.worker.start()

    def run(self, text, cancel):
        gestures = self.gesture_names()
        try:
            answer = self.llm.chat(system_prompt(gestures), text)
        except Exception as e:   # (no server, timeout, unexpected reply: reported, the robot does nothing)
            self.reply_pub.publish(String(data=json.dumps({"say": "", "steps": [], "problems": [f"model: {e}"]})))
            return
        reply, steps, problems = parse_plan(answer, gestures)
        self.reply_pub.publish(String(data=json.dumps({"say": reply, "steps": steps, "problems": problems})))
        for pr in problems:
            self.get_logger().warn(pr)
        if reply:
            self.say_pub.publish(String(data=reply))
        for step in steps:
            if cancel.is_set():
                break
            self.do(step, cancel)
        self.halt()

    def do(self, step, cancel):
        kind = step[0]
        if kind == "walk":
            _, vx, vy, wz, seconds = step
            if not self.walker_running():
                self.get_logger().warn("walking step skipped: the walking policy isn't running")
                return
            end = time.monotonic() + seconds
            while time.monotonic() < end and not cancel.is_set():
                t = Twist()
                t.linear.x, t.linear.y, t.angular.z = vx, vy, wz
                self.cmd_pub.publish(t)
                time.sleep(0.1)
            self.halt()
            cancel.wait(1.0)                          # the bridge eases the speed down: let it settle
        elif kind == "gesture":
            if not self.walker_stopped():
                self.get_logger().warn("gesture skipped: couldn't stop the walking policy")
                return
            self.gesture_pub.publish(String(data=step[1]))
            self.wait_gesture(cancel)
        elif kind == "say":
            self.say_pub.publish(String(data=step[1]))
            cancel.wait(min(0.08 * len(step[1]), 6.0))
        elif kind == "stand":
            self.halt()
            cancel.wait(step[1])
        elif kind == "stop":
            self.halt()

    def walker_running(self):
        if (self.status.get("walker") or {}).get("running"):
            return True
        if not self.auto_start or not self.start_client.wait_for_service(timeout_sec=1.0):
            return False
        self.start_client.call_async(Trigger.Request())
        for _ in range(50):                           # up to 5 s for the policy to take over
            time.sleep(0.1)
            if (self.status.get("walker") or {}).get("running"):
                return True
        return False

    def walker_stopped(self):
        """Gestures play only with the walking policy stopped (the dashboard refuses them otherwise)."""
        if not (self.status.get("walker") or {}).get("running"):
            return True
        if not self.stop_client.wait_for_service(timeout_sec=1.0):
            return False
        self.halt()
        time.sleep(1.0)                               # eased to a stand first
        self.stop_client.call_async(Trigger.Request())
        for _ in range(30):
            time.sleep(0.1)
            if not (self.status.get("walker") or {}).get("running"):
                return True
        return False

    def wait_gesture(self, cancel, timeout=30.0):
        end = time.monotonic() + timeout
        cancel.wait(1.0)                              # let it start
        while time.monotonic() < end and not cancel.is_set() and self.status.get("gesture"):
            cancel.wait(0.2)

    def halt(self):
        self.cmd_pub.publish(Twist())


def main():
    rclpy.init()
    node = LLMDriver()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.halt()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

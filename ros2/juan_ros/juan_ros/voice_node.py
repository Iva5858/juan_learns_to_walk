"""juan_voice: Juan's speaker in its own process. Plays what juan_control (voice:=node) asks for, the robot's own
sounds and speech (robot/sound.py: emotion chirps, chord speech, text to speech, sound files, microphone play-back),
so a stuck audio device or a crashing speech program can't touch the walking.

Subscribes /juan/voice/request (std_msgs/String, JSON from core.RemoteVoice); publishes /juan/voice/state (String,
JSON: backend, tts, volume, error, playing, files, emotions) once a second.

    ros2 run juan_ros juan_voice
"""
import json

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from juan_ros import core


class JuanVoice(Node):
    def __init__(self):
        super().__init__("juan_voice")
        p = lambda name, default: self.declare_parameter(name, default).value
        core.add_repo(p("repo", "") or None)
        from robot.sound import Voice
        self.voice = Voice(volume=p("volume", 0.7))
        self.state_pub = self.create_publisher(String, "juan/voice/state", 10)
        self.create_subscription(String, "juan/voice/request", self.on_request, 10)
        self.create_timer(1.0, self.publish_state)
        self.get_logger().info(f"voice: player {self.voice.backend}, speech {self.voice.tts}"
                               + (f" ({self.voice.error})" if self.voice.error else ""))

    def on_request(self, msg):
        err = core.play_request(self.voice, msg.data)
        if err:
            self.get_logger().warn(err)

    def publish_state(self):
        self.state_pub.publish(String(data=json.dumps(self.voice.state())))


def main():
    rclpy.init()
    node = JuanVoice()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

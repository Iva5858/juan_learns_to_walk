"""juan_camera: Juan's camera in its own process, published as JPEG frames for juan_control (camera:=node), the web
dashboard's video, face greeting and following, and any ROS tool (rqt_image_view, Foxglove, rosbag).

Publishes /camera/image/compressed (sensor_msgs/CompressedImage, format "jpeg"), at most fps frames a second. The
camera code is the robot's own (robot/camera.py on the Pi; robot/fake.py's test pattern with hardware:=fake). If it
fails, this node logs it and retries; the robot keeps walking.

    ros2 run juan_ros juan_camera                                  # on the Pi
    ros2 run juan_ros juan_camera --ros-args -p hardware:=fake     # anywhere (test pattern, needs OpenCV)
"""
import queue
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from juan_ros import core


class JuanCamera(Node):
    def __init__(self):
        super().__init__("juan_camera")
        p = lambda name, default: self.declare_parameter(name, default).value
        core.add_repo(p("repo", "") or None)
        hardware = p("hardware", "real")
        if hardware == "fake":
            from robot.fake import Camera
        else:
            from robot.camera import Camera
        self.camera = Camera()
        self.frame_id = p("frame_id", "camera")
        self.pub = self.create_publisher(CompressedImage, "camera/image/compressed", 2)
        self.frames = queue.Queue(maxsize=1)
        threading.Thread(target=self.pump, daemon=True).start()
        self.create_timer(1.0 / p("fps", 10.0), self.publish)
        self.get_logger().info(f"camera ({hardware}): {'ok' if self.camera.available else self.camera.error}")

    def pump(self):
        """Reads the camera's stream in its own thread (a stall here never blocks ROS), restarting on errors."""
        while True:
            try:
                for frame in self.camera.stream():
                    if self.frames.full():
                        try:
                            self.frames.get_nowait()
                        except queue.Empty:
                            pass
                    self.frames.put(frame)
            except Exception as e:
                self.get_logger().warn(f"camera: {e}", throttle_duration_sec=10.0)
            time.sleep(1.0)

    def publish(self):
        try:
            frame = self.frames.get_nowait()
        except queue.Empty:
            return
        msg = CompressedImage()
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), self.frame_id
        msg.format, msg.data = "jpeg", frame
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = JuanCamera()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

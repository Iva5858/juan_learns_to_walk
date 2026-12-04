"""For a robot running the plain dashboard (python3 -m robot.dashboard): juan_bridge, and optionally the local-LLM driver.

    ros2 launch juan_ros llm.launch.py dashboard_url:=http://<your-pi>.local:8000
    ros2 launch juan_ros llm.launch.py llm:=true model:=qwen2.5:7b
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory("juan_ros"), "config", "juan.yaml")
    url = LaunchConfiguration("dashboard_url")
    return LaunchDescription([
        DeclareLaunchArgument("dashboard_url", default_value="http://localhost:8000"),
        DeclareLaunchArgument("llm", default_value="false", description="also start the local-LLM driver"),
        DeclareLaunchArgument("model", default_value="qwen2.5:7b"),
        DeclareLaunchArgument("api", default_value="ollama"),
        DeclareLaunchArgument("llm_url", default_value="http://localhost:11434"),
        Node(package="juan_ros", executable="juan_bridge", name="juan_bridge", output="screen",
             parameters=[params, {"dashboard_url": url}]),
        Node(package="juan_ros", executable="juan_llm_driver", name="juan_llm_driver", output="screen",
             condition=IfCondition(LaunchConfiguration("llm")),
             parameters=[params, {"dashboard_url": url, "model": LaunchConfiguration("model"),
                                  "api": LaunchConfiguration("api"), "llm_url": LaunchConfiguration("llm_url")}]),
    ])

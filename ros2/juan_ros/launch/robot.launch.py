"""Juan's robot program on ROS 2: juan_control (servos, IMU, safety, walking, gestures, behaviours, web dashboard),
juan_camera and juan_voice each in its own process (respawned if they die).

    ros2 launch juan_ros robot.launch.py                       # on the Pi
    ros2 launch juan_ros robot.launch.py hardware:=fake        # anywhere: stand-in hardware, test-pattern camera
    ros2 launch juan_ros robot.launch.py hardware:=sim         # a computer with MuJoCo (the camera renders the sim)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def nodes(context):
    hw = LaunchConfiguration("hardware").perform(context)
    port = int(LaunchConfiguration("web_port").perform(context))
    separate_camera = hw != "sim"                   # the simulated camera renders the control node's own simulation
    out = [Node(package="juan_ros", executable="juan_control", name="juan_control", output="screen",
                parameters=[{"hardware": hw, "web_port": port, "camera": "node" if separate_camera else "local", "voice": "node",
                             "repo": LaunchConfiguration("repo").perform(context)}])]
    out.append(Node(package="juan_ros", executable="juan_voice", name="juan_voice", output="screen",
                    respawn=True, respawn_delay=2.0, parameters=[{"repo": LaunchConfiguration("repo").perform(context)}]))
    if separate_camera:
        out.append(Node(package="juan_ros", executable="juan_camera", name="juan_camera", output="screen",
                        respawn=True, respawn_delay=2.0,
                        parameters=[{"hardware": hw, "repo": LaunchConfiguration("repo").perform(context)}]))
    return out


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("hardware", default_value="real", description="real, fake or sim"),
        DeclareLaunchArgument("web_port", default_value="8000", description="the web dashboard's port (0: off)"),
        DeclareLaunchArgument("repo", default_value="", description="the juan_learns_to_walk folder ('' = $JUAN_REPO)"),
        OpaqueFunction(function=nodes),
    ])

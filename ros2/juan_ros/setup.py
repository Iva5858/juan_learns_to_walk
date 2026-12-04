from glob import glob

from setuptools import find_packages, setup

PACKAGE = "juan_ros"

setup(
    name=PACKAGE,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + PACKAGE]),
        ("share/" + PACKAGE, ["package.xml"]),
        ("share/" + PACKAGE + "/launch", glob("launch/*.py")),
        ("share/" + PACKAGE + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="ROS 2 port of Juan's robot program: control and camera nodes, a dashboard bridge, a local-LLM driver",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "juan_control = juan_ros.control_node:main",
            "juan_camera = juan_ros.camera_node:main",
            "juan_voice = juan_ros.voice_node:main",
            "juan_bridge = juan_ros.bridge_node:main",
            "juan_llm_driver = juan_ros.llm_driver_node:main",
        ],
    },
)

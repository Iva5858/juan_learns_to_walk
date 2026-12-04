#!/usr/bin/env bash
# The nodes under a real ROS 2 install, on the fake robot: launches robot.launch.py hardware:=fake on a private ROS
# domain, then checks every topic and service from outside (joint states, IMU, camera rate, diagnostics, boot, start
# walking, /cmd_vel reaching the walker, speech through the voice node, a gesture, the generic action topic, a
# behaviour switch, the web dashboard in the same process, the camera node respawning). ~2 min.
#   JUAN_REPO=~/juan_learns_to_walk bash ros2/juan_ros/test/ros_smoke_test.sh     (in the ROS 2 environment, with
#   the package built in ~/ros2_ws: see ros2/README.md)
tmo() { local s=$1; shift; perl -e 'alarm shift; exec @ARGV' "$s" "$@"; }
cd ~/ros2_ws && colcon build --symlink-install >/dev/null 2>&1 && source install/setup.bash
export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST JUAN_REPO=${JUAN_REPO:?set JUAN_REPO to the juan_learns_to_walk folder}
ros2 launch juan_ros robot.launch.py hardware:=fake web_port:=8011 > /tmp/claude-juan-launch.log 2>&1 &
LP=$!
sleep 15
echo "== nodes"; tmo 10 ros2 node list
echo "== topics"; tmo 10 ros2 topic list | sort | tr '\n' ' '; echo
echo "== services"; tmo 10 ros2 service list | grep juan | sort | tr '\n' ' '; echo
echo "== joint_states"; tmo 8 ros2 topic echo --once /joint_states --field name 2>&1 | head -3; tmo 8 ros2 topic echo --once /joint_states --field position 2>&1 | head -3
echo "== imu orientation"; tmo 8 ros2 topic echo --once /imu/data --field orientation 2>&1 | tr '\n' ' '; echo
echo "== camera rate"; tmo 8 ros2 topic hz /camera/image/compressed 2>&1 | grep average | head -1
echo "== diagnostics"; tmo 8 ros2 topic echo --once /diagnostics 2>&1 | grep -E "  name:|  message:" | head -6
echo "== boot"; tmo 15 ros2 service call /juan/boot std_srvs/srv/Trigger 2>&1 | tail -1
sleep 6
echo "== start_walking"; tmo 15 ros2 service call /juan/start_walking std_srvs/srv/Trigger 2>&1 | tail -1
sleep 2
echo "== cmd_vel 0.2 m/s + 0.3 rad/s for 3 s"; tmo 4 ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}, angular: {z: 0.3}}" >/dev/null 2>&1
tmo 8 ros2 topic echo --once /juan/status --field data 2>&1 | head -1 | cut -c1-400
echo "== say + voice state"; tmo 5 ros2 topic pub --once /juan/say std_msgs/msg/String "{data: hello}" >/dev/null 2>&1; tmo 8 ros2 topic echo --once /juan/voice/state --field data 2>&1 | head -1 | cut -c1-250
echo "== stop_walking"; tmo 15 ros2 service call /juan/stop_walking std_srvs/srv/Trigger 2>&1 | tail -1
echo "== gesture nod"; tmo 5 ros2 topic pub --once /juan/gesture std_msgs/msg/String "{data: nod}" >/dev/null 2>&1; sleep 1; tmo 8 ros2 topic echo --once /juan/status --field data 2>&1 | head -1 | cut -c1-120
echo "== action topic"; (tmo 10 ros2 topic echo --once /juan/action_result --field data > /tmp/claude-juan-ar.txt 2>&1 &); sleep 2; tmo 6 ros2 topic pub --once /juan/action std_msgs/msg/String '{data: "{\"name\": \"heartbeat\"}"}' >/dev/null 2>&1; sleep 3; head -1 /tmp/claude-juan-ar.txt
echo "== follow off (SetBool)"; tmo 15 ros2 service call /juan/follow std_srvs/srv/SetBool "{data: false}" 2>&1 | tail -1
echo "== web dashboard in the same process"; curl -s localhost:8011/api/state | python3 -c "import json,sys; d=json.load(sys.stdin); print('web ok, mode', d['mode'], '| walker', d['walker']['status'], '| camera', d['camera']['error'], '| voice', d['personality']['voice']['error'])"
echo "== camera node killed: respawned?"; pkill -f "lib/juan_ros/juan_camera"; sleep 5; tmo 8 ros2 node list | grep camera
kill -INT $LP; sleep 8; pkill -f "ros2 launch juan_ros"; sleep 2; pkill -9 -f "lib/juan_ros/juan_" 2>/dev/null
echo "== launch log: errors"; grep -iE "error|traceback" /tmp/claude-juan-launch.log | head -12
echo "== launch log: shutdown"; tail -4 /tmp/claude-juan-launch.log

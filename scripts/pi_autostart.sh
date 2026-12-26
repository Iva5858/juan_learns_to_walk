#!/usr/bin/env bash
# Run ONCE on the robot's Raspberry Pi (it asks for sudo). Afterwards: switch Juan on, wait about a minute, open
# http://<your-pi>.local:8000 on the phone. The page's Status tab has "Power off Juan": squat, relax, copy the walk
# logs to the computer if it is on the network, then the Pi turns off. No computer needed.
#
#   ./scripts/pi_autostart.sh [--ros | --plain] [<user>@<your-mac>.local:<repo on the Mac>/robot/logs/]
#   ./scripts/pi_autostart.sh --remove        # back to starting the dashboard by hand
#
# It sets up:
#   1. a systemd service, juan, that starts the robot program at boot and again if it crashes:
#        --plain (default)  python3 -m robot.dashboard
#        --ros              ros2 launch juan_ros robot.launch.py (ROS 2 in /opt/ros, workspace in ~/ros2_ws: ros2/README.md)
#      Stopping it (sudo systemctl stop juan, or power off) is Ctrl+C for the program: squat, then relax.
#      Starting the program by hand needs the service stopped first (the port is taken): sudo systemctl stop juan
#   2. `sudo systemctl poweroff` without a password for this user only (/etc/sudoers.d/juan-poweroff), so the page
#      can power off;
#   3. with a destination: ~/.config/juan/log_target, this Pi's ssh key, and the key on the computer (asks for the
#      computer's password once; on a Mac, System Settings > General > Sharing > Remote Login must be on);
#   4. avahi-daemon if missing (Ubuntu Server lacks it), so <your-pi>.local resolves.
# Nothing moves at boot: the servos stay relaxed until Boot is pressed on the page.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
ME=$(id -un)
MODE=plain
TARGET=""
for a in "$@"; do
    case $a in
        --ros) MODE=ros ;;
        --plain) MODE=plain ;;
        --remove) MODE=remove ;;
        -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
        -*) echo "unknown option $a" >&2; exit 1 ;;
        *) TARGET=$a ;;
    esac
done

if [[ $MODE == remove ]]; then
    sudo systemctl disable --now juan 2>/dev/null || true
    sudo rm -f /etc/systemd/system/juan.service /etc/sudoers.d/juan-poweroff
    sudo systemctl daemon-reload
    echo "Removed the juan service and the power-off permission (~/.config/juan/log_target and the ssh key are kept)."
    exit 0
fi

echo "=== 1/4 service juan ($MODE), $REPO as $ME"
if [[ $MODE == ros ]]; then
    DISTRO=$(ls /opt/ros 2>/dev/null | head -1 || true)
    [[ -n $DISTRO ]] || { echo "!! no ROS 2 in /opt/ros: install it first (ros2/README.md), or use --plain" >&2; exit 1; }
    [[ -f $HOME/ros2_ws/install/setup.bash ]] || { echo "!! no ~/ros2_ws/install/setup.bash: build the workspace first (ros2/README.md)" >&2; exit 1; }
    START="/bin/bash -c 'source /opt/ros/$DISTRO/setup.bash && source $HOME/ros2_ws/install/setup.bash && exec ros2 launch juan_ros robot.launch.py repo:=$REPO'"
else
    START="$(command -v python3) -m robot.dashboard"
fi
UNIT=$(mktemp)
cat > "$UNIT" <<EOF
[Unit]
Description=Juan's robot program (web dashboard on port 8000)
After=network.target

[Service]
User=$ME
WorkingDirectory=$REPO
Environment=PYTHONUNBUFFERED=1 JUAN_REPO=$REPO
ExecStart=$START
KillSignal=SIGINT
TimeoutStopSec=20
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
sudo install -m 0644 "$UNIT" /etc/systemd/system/juan.service
rm -f "$UNIT"
sudo systemctl daemon-reload
sudo systemctl enable juan
echo "   enabled: starts at every boot (now: sudo systemctl start juan; its output: journalctl -u juan -f)"

echo "=== 2/4 power off from the page"
RULE=$(mktemp)
echo "$ME ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff" > "$RULE"
sudo visudo -cqf "$RULE"
sudo install -m 0440 "$RULE" /etc/sudoers.d/juan-poweroff
rm -f "$RULE"
sudo -n -l /usr/bin/systemctl poweroff > /dev/null && echo "   allowed for $ME"

echo "=== 3/4 copying the logs to the computer"
if [[ -n $TARGET ]]; then
    [[ $TARGET == *:* ]] || { echo "!! the destination is <user>@<computer>:<folder>/, e.g. me@my-mac.local:Projects/juan_learns_to_walk/robot/logs/" >&2; exit 1; }
    mkdir -p ~/.config/juan
    echo "$TARGET" > ~/.config/juan/log_target
    [[ -f ~/.ssh/id_ed25519 ]] || ssh-keygen -q -t ed25519 -N "" -f ~/.ssh/id_ed25519 -C "juan-pi"
    HOSTPART=${TARGET%%:*}
    if ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new "$HOSTPART" true 2>/dev/null; then
        echo "   $HOSTPART already accepts this Pi's key"
    else
        echo "   putting this Pi's key on $HOSTPART (its password, once):"
        ssh-copy-id -i ~/.ssh/id_ed25519.pub -o StrictHostKeyChecking=accept-new "$HOSTPART" \
            || echo "!! couldn't reach $HOSTPART: run this script again with the computer on the same network"
    fi
    echo "   logs go to $TARGET"
elif [[ -f ~/.config/juan/log_target ]]; then
    echo "   kept: $(cat ~/.config/juan/log_target)"
else
    echo "   no destination given: logs stay on the Pi (run again with <user>@<computer>:<folder>/ to add one)"
fi

echo "=== 4/4 $(hostname).local on the network"
if systemctl is-active --quiet avahi-daemon; then
    echo "   avahi-daemon running"
else
    sudo apt-get install -y avahi-daemon && sudo systemctl enable --now avahi-daemon
fi
echo "Done. Reboot to try it: sudo reboot, then http://$(hostname).local:8000"

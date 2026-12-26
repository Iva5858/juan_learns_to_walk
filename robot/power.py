"""Turning the Pi off from the page, after copying the walk logs to the computer if it is on the network.

The computer to copy to is set once on the Pi, in a file outside the repository (it names a person's computer):

    ~/.config/juan/log_target      one line, an rsync destination, e.g.
                                   <user>@<your-mac>.local:Projects/juan_learns_to_walk/robot/logs/

`scripts/pi_autostart.sh <that destination>` writes it, makes the Pi's ssh key, and allows `systemctl poweroff`
without a password. The copy uses that key (BatchMode: never asks for a password) and gives up after a few
seconds when the computer isn't there; the logs stay on the Pi and go with the next copy (rsync sends only
what is new). Only the real robot powers off: on the fake or simulated robot this would turn off the computer.
"""
import os
import subprocess

TARGET_FILE = os.path.expanduser("~/.config/juan/log_target")
CONNECT_S = 4          # ssh: how long to look for the computer
COPY_S = 90            # the whole copy, at most


def log_target(path=TARGET_FILE):
    """The rsync destination from TARGET_FILE, or None when it isn't set."""
    try:
        with open(path) as f:
            line = f.read().strip()
    except OSError:
        return None
    return line or None


def copy_logs(log_dir, target, timeout=COPY_S):
    """rsync log_dir to target over ssh. Returns (copied, message); never raises."""
    if not target:
        return False, f"logs not copied: no computer set ({TARGET_FILE})"
    if not os.path.isdir(log_dir):
        return False, f"logs not copied: no folder {log_dir}"
    ssh = f"ssh -o BatchMode=yes -o ConnectTimeout={CONNECT_S} -o StrictHostKeyChecking=accept-new"
    cmd = ["rsync", "-az", "--exclude", "fake/", "--exclude", "sim/", "-e", ssh, log_dir.rstrip("/") + "/", target]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return False, "logs not copied: rsync is not installed"
    except subprocess.TimeoutExpired:
        return False, f"logs not copied: the copy took over {timeout} s"
    if r.returncode == 0:
        return True, f"logs copied to {target.split(':')[0]}"
    err = (r.stderr.strip().splitlines() or ["?"])[-1]
    return False, f"logs not copied (computer not found or refused): {err}"


SYSTEMCTL = "/usr/bin/systemctl"


def can_poweroff():
    """None if `sudo systemctl poweroff` is allowed without a password (scripts/pi_autostart.sh), else why not."""
    try:
        r = subprocess.run(["sudo", "-n", "-l", SYSTEMCTL, "poweroff"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"can't power off: {e}"
    return None if r.returncode == 0 else "can't power off without a password: run scripts/pi_autostart.sh on the Pi once"


def poweroff(delay_s=1.0):
    """Power off in delay_s (a thread: the page's reply goes out first)."""
    import threading
    threading.Timer(delay_s, subprocess.run, args=(["sudo", "-n", SYSTEMCTL, "poweroff"],)).start()

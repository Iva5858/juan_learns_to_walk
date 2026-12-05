#!/usr/bin/env bash
# Bring the robot's Raspberry Pi up to date with this computer, in one go:
#   1. the code: the Pi checks out the same branch and pulls it from GitHub (push it first);
#      the Pi's own robot/calibration.json is kept whatever the branch holds;
#   2. what git doesn't carry: the speech and face models (robot/models/) and the policies that have a role in
#      robot/policies/roles.json (walk, speed, follow, getup: scripts/policies.py), committed or not; the rest of the
#      exports stay on this computer (without roles.json: every exported policy, as before);
#   3. with --install, the Pi packages for voice and faces (OpenCV, Vosk, sounddevice; asks for sudo).
# It doesn't start anything: run python3 -m robot.dashboard on the Pi afterwards.
#
# PI is the ssh login of YOUR Raspberry Pi (user@host). There is no default: without PI the script stops.
#
#   PI=<user>@<your-pi>.local ./scripts/deploy_pi.sh             # code + models + policies
#   PI=<user>@<your-pi>.local ./scripts/deploy_pi.sh --install   # + install the voice and face packages on the Pi
#   PI=<user>@<ip address> ./scripts/deploy_pi.sh                # if <your-pi>.local doesn't resolve
set -euo pipefail
cd "$(dirname "$0")/.."
PI=${PI:?set PI to your own Raspberry Pi, e.g. PI=<user>@<your-pi>.local ./scripts/deploy_pi.sh}
DIR=${DIR:-juan_learns_to_walk}
BRANCH=${BRANCH:-$(git branch --show-current)}

if [[ -n $(git log "origin/$BRANCH..$BRANCH" 2>/dev/null) ]]; then
    echo "!! $BRANCH has commits that aren't on GitHub: push them first (git push origin $BRANCH)." >&2
    exit 1
fi
[[ -n $(git status --porcelain --untracked-files=no) ]] && echo "note: uncommitted changes here won't reach the Pi (commit and push them)."

echo "=== 1/3 code: $BRANCH on $PI:$DIR"
ssh "$PI" "set -e; cd $DIR
    # Stop before touching calibration or policies if the Pi's Git database is damaged.
    if ! git fsck --full --no-dangling; then
        echo 'Pi Git integrity check failed; calibration and policies have not been touched.' >&2
        echo 'On the Mac: python3 scripts/repair_pi_git.py <full corrupt object ID>' >&2
        exit 1
    fi
    # The Pi's own calibration: kept in ~/juan_calibration/ (one copy per deploy, never overwritten) and
    # put back whatever happens, a failed pull included
    mkdir -p ~/juan_calibration; CAL=~/juan_calibration/calibration_\$(date +%Y%m%d_%H%M%S).json
    # A file equal to git's is almost never the Pi's own: an earlier deploy was cut off before putting it back
    # (Dec 4: a dropped hotspot link left git's old calibration in place). Stop and name the copies to check.
    if git diff --quiet HEAD -- robot/calibration.json 2>/dev/null && [ -z \"${KEEP_GIT_CALIBRATION:-}\" ]; then
        echo '!! robot/calibration.json on the Pi is the same as git'\''s: probably not this robot'\''s calibration.' >&2
        echo '   Its saved copies (newest first; put the right one back with cp, then deploy again):' >&2
        ls -lt ~/juan_calibration/ | head -6 | sed 's/^/     /' >&2
        echo '   If git'\''s really is the right one: KEEP_GIT_CALIBRATION=1 ./scripts/deploy_pi.sh' >&2
        exit 1
    fi
    [ -f robot/calibration.json ] && cp robot/calibration.json \$CAL
    # put back on any exit, a dropped ssh link (HUP) or Ctrl-C included
    trap '[ -f \$CAL ] && cp \$CAL robot/calibration.json' EXIT
    trap 'exit 1' HUP INT TERM PIPE
    git checkout -q -- robot/calibration.json 2>/dev/null || rm -f robot/calibration.json   # out of git's way
    git checkout -q -- robot/policies/ 2>/dev/null || true   # the Pi's copies, changed or not in git:
    git clean -fq -- 'robot/policies/*.npz'                   # step 2 copies this computer's over them
    git fetch --prune -q
    git checkout -q $BRANCH 2>/dev/null || git checkout -q -b $BRANCH origin/$BRANCH
    git pull -q --ff-only
    [ -f \$CAL ] && cp \$CAL robot/calibration.json
    echo \"   now at \$(git log --oneline -1)\"
    git status --short robot/calibration.json | sed 's/^/   (the Pi keeps its own calibration) /'"

echo "=== 2/3 models and policies"
rsync -az robot/models/ "$PI:$DIR/robot/models/"
if [[ -f robot/policies/roles.json ]]; then
    # roles.json too: the Pi's is git's, which names the roles of the last commit (their files may not be there)
    { python3 scripts/policies.py --files; echo roles.json; } | rsync -az --files-from=- robot/policies/ "$PI:$DIR/robot/policies/"
    python3 scripts/policies.py | sed 's/^/   /'
else
    rsync -az --include='*/' --include='*.npz' --exclude='*' robot/policies/ "$PI:$DIR/robot/policies/"   # with getup/
    ssh "$PI" "cd $DIR/robot/policies && ls *.npz getup/*.npz 2>/dev/null | sed 's/^/   /'"
fi

if [[ ${1:-} == --install ]]; then
    echo "=== 3/3 packages for voice and faces"
    ssh -t "$PI" "sudo apt-get install -y python3-opencv libportaudio2 &&pip3 install --user --break-system-packages 'vosk==0.3.44' sounddevice"
else
    echo "=== 3/3 packages: skipped (add --install the first time)"
fi
echo "=== done. On the Pi: cd $DIR && python3 -m robot.dashboard"

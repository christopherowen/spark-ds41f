#!/usr/bin/env bash
# One window of about 30 minutes on a dgx node: the record of the late copies, then four code requests repeated with even misses and with prompt gaps.
# window.sh [ARM...]   ARM: pieces-N, even-code-N, gaps-code-N. Needs a hold that names two-chunks-a-layer, and ~/prompt-gaps as node.sh of 2026-12-28-prompt-gaps leaves it.
#   cd ~/prompt-gaps/repo && git fetch -q origin exp/2026-12-29-late-copies && git checkout -q --detach FETCH_HEAD \
#     && setsid -f bash experiments/2026-12-29-late-copies/window.sh > ~/prompt-gaps/window.txt 2>&1 < /dev/null
set -uo pipefail
cd ~/prompt-gaps/repo || exit 1
here=experiments/2026-12-28-prompt-gaps out=~/prompt-gaps/runs
arms=("$@"); (( $# )) || arms=(${ARMS:-pieces-1 even-code-1 gaps-code-1})
[[ -f $here/tp1.local.json && -f config/nodes-tp1.local.json ]] || { echo "node.sh has not prepared this checkout"; exit 1; }
export SONAR=$(ls -d ~/projects/spark-ds41f/.work/sonar/"$(jq -r .revision config/sonar.json)") || exit 1
echo "$(date -u +%T) at $(git log --oneline -1)"
for arm in "${arms[@]}"; do
    [[ -e ~/prompt-gaps/stop ]] && { echo "stopped before $arm"; exit 3; }
    [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *two-chunks-a-layer* ]] || { echo "the hold does not name two-chunks-a-layer, stopped before $arm"; exit 3; }
    [[ -z $(docker ps -q) ]] || { echo "a container runs on this node, stopped before $arm"; exit 3; }
    (( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) >= 40 )) || { echo "less than 40 GiB of free disk, stopped before $arm"; exit 3; }
    grep -q "^done" $out/$arm/client.txt ~/prompt-gaps/late-copies/$arm/client.txt 2>/dev/null && continue
    echo "$(date -u +%T) $arm"
    case $arm in
        pieces-*) experiments/2026-12-29-late-copies/boot.sh "$arm" > ~/prompt-gaps/$arm.log 2>&1 ;;
        even-*) $here/arm.sh "$arm" 45182f57d33 code4 $out > $out/$arm.log 2>&1 ;;
        gaps-*) $here/arm.sh "$arm" 9898f30a6fa code4 $out > $out/$arm.log 2>&1 ;;
    esac || echo "$arm failed"
done
echo "$(date -u +%T) all done"

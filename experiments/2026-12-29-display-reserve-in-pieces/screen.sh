#!/usr/bin/env bash
# screen.sh [no-screen]: can a screen write into the memory the tables take, or they into its picture? About 2 minutes, no engine.
# Takes the display's reserve and at most 3 GiB. Needs sudo for the console and the connector; changes nothing that stays.
set -uo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
image=${IMAGE:-spark-ds41f:exp-candidate-91-r12} new=$(git rev-parse --verify "${NEW:-HEAD}^{commit}") || exit 1
exp=experiments/2026-12-29-display-reserve-in-pieces name=display-reserve-$$
(( $(awk '/MemAvailable/{print int($2 / 1048576)}' /proc/meminfo) > 12 )) || { echo "too little memory available"; exit 3; }
[[ ${1:-} == no-screen || -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
here=$(mktemp -d "$PWD/cache/reserve-XXXXXX"); mkdir "$here/talk"
trap 'docker rm -f "$name" > /dev/null 2>&1; sudo -n rm -rf "$here"' EXIT
for f in reserve.py screen_hold.py screen.py; do git show "$new:$exp/$f" > "$here/$f"; done
git show "$new:packages/spark_ds41/spark_ds41/worker/display_carveout.py" > "$here/new.py"
echo "== $(hostname) $(date -u +%FT%TZ), commit $new"
docker run -d --name "$name" --pull=never --network=none --gpus all --ipc host --memory=3g --memory-swap=3g --cpuset-cpus="${CPUS:-0-4}" \
    --pids-limit=512 -v "$here:/r:ro" -v "$here/talk:/talk" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/r \
    -v "$here/new.py:/usr/local/lib/python3.14/dist-packages/spark_ds41/worker/display_carveout.py:ro" \
    --entrypoint python3 "$image" /r/screen_hold.py > /dev/null || exit 1
for i in $(seq 90); do docker logs "$name" 2>/dev/null | grep -q ready && break; sleep 1; done
since=$(date "+%F %T")
sudo -n timeout --signal=INT 300 python3 "$here/screen.py" "$here/talk" "$@"
echo "-- the GPU half"; docker logs "$name" 2>&1 | grep -vE "^$|Importing|warn" | tail -40
echo "-- kernel messages"; sudo -n journalctl -k --since "$since" --no-pager -o cat | sort | uniq -c | cut -c1-200 | tail -20

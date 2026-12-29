#!/usr/bin/env bash
# visit.sh HOLDER END   8 against 16 requests at a time on one Spark, two boots each, about 80 minutes. HOLDER is a word in this node's hold, END is HHMM (UTC): no boot starts later than 21 minutes before it.
# Works in ~/sixteen-requests with the checkout ~/memory-round-two/repo, which the profile names, and a container of its own, changes no setting under /proc or /sys, and leaves the hold in place. Start:
#   mkdir -p ~/sixteen-requests && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-sixteen-requests \
#     && git show FETCH_HEAD:experiments/2026-12-29-sixteen-requests/visit.sh > ~/sixteen-requests/visit.sh \
#     && setsid -f bash ~/sixteen-requests/visit.sh HOLDER END > ~/sixteen-requests/visit.txt 2>&1 < /dev/null
# SEED: a kernel cache of this node, which is copied and only read.
set -uo pipefail
holder=${1:?a word in the hold of this node} end=${2:?HHMM}
work=~/sixteen-requests main=~/projects/spark-ds41f repo=~/memory-round-two/repo here=experiments/2026-12-29-sixteen-requests
left() { echo $(( $(date -u -d "${end:0:2}:${end:2:2}" +%s) - $(date +%s) )); }
mine() { [[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"$holder"* ]]; }
mine || { echo "the hold does not name $holder"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) >= 40 )) || { echo "less than 40 GiB of free disk"; exit 1; }
mkdir -p ${repo%/*} && [[ -d $repo/.git ]] || { git clone -q --shared --no-checkout $main $repo && git -C $repo remote set-url origin "$(git -C $main remote get-url origin)"; } || exit 1
cd $repo && git fetch -q origin exp/2026-12-29-sixteen-requests && git checkout -q --detach FETCH_HEAD || exit 1
printf '{\n  "schema_version": 1,\n  "ssh_user": "%s",\n  "nodes": [\n    {"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}\n  ]\n}\n' "$USER" "$(hostname)" > config/nodes-tp1.local.json
[[ -z ${SEED:-} || -e cache/cold ]] || { mkdir -p cache && cp -r "$SEED" cache/cold; }
echo "$(date -u +%T) $(git log --oneline -1)"; mkdir -p $work/runs
for boot in seats-8-1 seats-16-1 seats-16-2 seats-8-2; do
    mine || { echo "the hold names somebody else, stopped before $boot"; exit 3; }
    (( $(left) > 1260 )) || { echo "no time for $boot"; break; }
    echo "$(date -u +%T) $boot"
    timeout --signal=TERM $(( $(left) - 30 )) env END=$end PARTS=seats PROFILE=$here/${boot%-*}.json bash experiments/2026-12-29-memory-round-two/boot.sh $boot "$(git rev-parse HEAD)" $work/runs > $work/runs/$boot.log 2>&1 ||
        { echo "$boot failed: $(tail -3 $work/runs/$boot.log | cut -c1-300)"; docker logs --timestamps memory-round-two > $work/runs/$boot/engine-failed.log 2>&1; docker rm -f memory-round-two > /dev/null 2>&1; break; }
    grep -E "_take_memory_back|stay without memory" $work/runs/$boot/engine.log | cut -c1-240
    grep -E "decode" $work/runs/$boot/seats.txt | sed -E 's/ prompt .*GB/ GB/'
done
echo "$(date -u +%T) all done"

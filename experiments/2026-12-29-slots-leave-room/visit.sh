#!/usr/bin/env bash
# visit.sh HOLDER END [PART...]   The slots that leave room for what others take, on one Spark: unit tests, then one boot. HOLDER is a word in this node's hold, END is HHMM (UTC).
#   Without a PART: the unit tests, then the order of requests that leaves the least memory (worst.py), about 20 minutes. With PARTs of worst.py (`long`): no tests, only a boot with these.
# Works in ~/slots-leave-room with the checkout ~/memory-round-two/repo, which the profile names, and a container of its own, changes no setting under /proc or /sys, and leaves the hold in place. Start:
#   mkdir -p ~/slots-leave-room && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-one-spark-memory \
#     && git show FETCH_HEAD:experiments/2026-12-29-slots-leave-room/visit.sh > ~/slots-leave-room/visit.sh \
#     && setsid -f bash ~/slots-leave-room/visit.sh HOLDER END > ~/slots-leave-room/visit.txt 2>&1 < /dev/null
# BRANCH: another branch that contains these scripts: exp/2026-12-29-slots-leave-room is this change alone, exp/2026-12-29-one-spark-memory has the return of PyTorch's cache too, on the candidate's r19.
# SEED: a kernel cache of this node, which is copied and only read. Without it the start compiles everything (six minutes).
set -uo pipefail
holder=${1:?a word in the hold of this node} end=${2:?HHMM}; shift 2; parts=$*
work=~/slots-leave-room main=~/projects/spark-ds41f repo=~/memory-round-two/repo round=experiments/2026-12-29-memory-round-two
left() { echo $(( $(date -u -d "${end:0:2}:${end:2:2}" +%s) - $(date +%s) )); }
[[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"$holder"* ]] || { echo "the hold does not name $holder"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) >= 40 )) || { echo "less than 40 GiB of free disk"; exit 1; }
for layer in 1 14; do ls $main/cache/spark-ds41f/engram-*/engram-layer$layer-tp1-rank0-*.packed > /dev/null || { echo "no packed Engram file of layer $layer"; exit 1; }; done
mkdir -p ${repo%/*} && [[ -d $repo/.git ]] || { git clone -q --shared --no-checkout $main $repo && git -C $repo remote set-url origin "$(git -C $main remote get-url origin)"; } || exit 1
cd $repo && git fetch -q origin ${BRANCH:-exp/2026-12-29-one-spark-memory} && git checkout -q --detach FETCH_HEAD || exit 1
printf '{\n  "schema_version": 1,\n  "ssh_user": "%s",\n  "nodes": [\n    {"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}\n  ]\n}\n' "$USER" "$(hostname)" > config/nodes-tp1.local.json
echo "$(date -u +%T) $(git log --oneline -1); node up since $(uptime -s), its clock $(date +%Z); screens: $(cat /sys/class/drm/card*-*/status | grep -cx connected) connected"
if [[ -z $parts ]]; then
    bash $round/tests.sh $work/tests 420; echo "$(date -u +%T) unit tests: exit $?"
fi
[[ -z ${SEED:-} || -e cache/cold ]] || { mkdir -p cache && cp -r "$SEED" cache/cold; }
(( $(left) > 300 )) || { echo "no time for the boot"; exit 1; }
name=new-$(( $(ls -d $work/runs/new-* 2> /dev/null | grep -vc '\.log$') + 1 )); mkdir -p $work/runs
echo "$(date -u +%T) $name"
timeout --signal=TERM $(( $(left) - 30 )) env END=$end PARTS=worst WORST="$parts" bash $round/boot.sh $name "$(git rev-parse HEAD)" $work/runs > $work/runs/$name.log 2>&1 ||
    { echo "$name failed: $(tail -3 $work/runs/$name.log | cut -c1-300)"; docker logs --timestamps memory-round-two > $work/runs/$name/engine-failed.log 2>&1; docker rm -f memory-round-two > /dev/null 2>&1; }
grep -vE 'INFO|WARN' $work/runs/$name/summary.txt; cat $work/runs/$name/worst.txt
grep -hE "_release_memory|_lend_to_step|_take_memory_back|stay without memory|PyTorch's cache gave" $work/runs/$name/engine.log | cut -c1-260
echo "$(date -u +%T) all done"

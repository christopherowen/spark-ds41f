#!/usr/bin/env bash
# All of it on one node with 64 KiB pages, about 20 minutes: visit.sh HOLDER   HOLDER is a word in this node's hold.
# Changes no setting under /proc or /sys. Works in ~/memory-one-cpu with a checkout and a container of its own; leaves the hold in place. Start:
#   mkdir -p ~/memory-one-cpu && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-memory-on-one-cpu \
#     && git show FETCH_HEAD:experiments/2026-12-29-memory-on-one-cpu/visit.sh > ~/memory-one-cpu/visit.sh \
#     && setsid -f bash ~/memory-one-cpu/visit.sh HOLDER > ~/memory-one-cpu/visit.txt 2>&1 < /dev/null
#
#   old   8090b70965a, candidate-91 r14 with its fixes
#   new   this branch
set -uo pipefail
holder=${1:?a word in the hold of this node}
work=~/memory-one-cpu main=~/projects/spark-ds41f out=~/memory-one-cpu/runs here=experiments/2026-12-29-memory-on-one-cpu old=8090b70965a
mine() { [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *"$holder"* ]]; }
mine || { echo "the hold does not name $holder"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) >= 40 )) || { echo "less than 40 GiB of free disk"; exit 1; }
for layer in 1 14; do ls $main/cache/spark-ds41f/engram-*/engram-layer$layer-tp1-rank0-*.packed > /dev/null || { echo "no packed Engram file of layer $layer"; exit 1; }; done
docker image inspect spark-ds41f:exp-candidate-91-r12 > /dev/null 2>&1 || { echo "the image of r12 is not here"; exit 1; }
mkdir -p $out
[[ -d $work/repo/.git ]] || { git clone -q --shared --no-checkout $main $work/repo && git -C $work/repo remote set-url origin "$(git -C $main remote get-url origin)"; } || exit 1
cd $work/repo
git fetch -q origin exp/2026-12-29-memory-on-one-cpu && git checkout -q --detach FETCH_HEAD && git cat-file -e $old || exit 1
new=$(git rev-parse HEAD)
printf '{\n  "schema_version": 1,\n  "ssh_user": "%s",\n  "nodes": [\n    {"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}\n  ]\n}\n' "$USER" "$(hostname)" > config/nodes-tp1.local.json
echo "$(date -u +%T) $(git log --oneline -1)"
for i in 1 2 3; do $here/unit.sh $out/unit-lists-$i.txt "$new" tests/test_cpu_lists.py -s; done
$here/unit.sh $out/unit-memory.txt "$new" tests/test_prompt_memory.py tests/kernels/test_prepare_memory_awareness.py tests/v1/worker/test_prepare_kernels.py tests/v1/worker/test_roce_cpu_affinity.py
grep -hE "MiB on the list" $out/unit-lists-*.txt
grep -q "exit 0" $out/unit-lists-1.txt || { echo "the tests of the lists failed, no boots"; exit 1; }
for boot in old-1 new-1 new-2 old-2; do
    mine || { echo "the hold names somebody else, stopped before $boot"; exit 3; }
    [[ -e $work/stop ]] && { echo "stopped before $boot"; exit 3; }
    kind=${boot%-*}; echo "$(date -u +%T) $boot"
    $here/boot.sh $boot "${!kind}" $out > $out/$boot.log 2>&1 || { echo "$boot failed: $(tail -3 $out/$boot/start.txt | cut -c1-300)"; exit 1; }
done
python3 $here/table.py $out | tee $out/table.txt
echo "$(date -u +%T) all done"

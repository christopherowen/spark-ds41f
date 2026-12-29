#!/usr/bin/env bash
# Prompts of 1,000 to 4,095 tokens on one node with 64 KiB pages, about 20 minutes: visit.sh HOLDER   HOLDER is a word in this node's hold.
# Changes no setting under /proc or /sys. Works in ~/middle-prompts with a checkout and a container of its own; leaves the hold in place. Start:
#   mkdir -p ~/middle-prompts && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-memory-of-middle-prompts \
#     && git show FETCH_HEAD:experiments/2026-12-29-memory-of-middle-prompts/visit.sh > ~/middle-prompts/visit.sh \
#     && setsid -f bash ~/middle-prompts/visit.sh HOLDER > ~/middle-prompts/visit.txt 2>&1 < /dev/null
#
#   old   8090b70965a, candidate-91 r14 with its fixes
#   new   this branch
set -uo pipefail
holder=${1:?a word in the hold of this node}
work=~/middle-prompts main=~/projects/spark-ds41f out=~/middle-prompts/runs here=experiments/2026-12-29-memory-of-middle-prompts old=8090b70965a
mine() { [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *"$holder"* ]]; }
mine || { echo "the hold does not name $holder"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) >= 40 )) || { echo "less than 40 GiB of free disk"; exit 1; }
for layer in 1 14; do ls $main/cache/spark-ds41f/engram-*/engram-layer$layer-tp1-rank0-*.packed > /dev/null || { echo "no packed Engram file of layer $layer"; exit 1; }; done
docker image inspect spark-ds41f:exp-candidate-91-r12 > /dev/null 2>&1 || { echo "the image of r12 is not here"; exit 1; }
mkdir -p $out
[[ -d $work/repo/.git ]] || { git clone -q --shared --no-checkout $main $work/repo && git -C $work/repo remote set-url origin "$(git -C $main remote get-url origin)"; } || exit 1
cd $work/repo
git fetch -q origin exp/2026-12-29-memory-of-middle-prompts && git checkout -q --detach FETCH_HEAD && git cat-file -e $old || exit 1
new=$(git rev-parse HEAD)
printf '{\n  "schema_version": 1,\n  "ssh_user": "%s",\n  "nodes": [\n    {"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}\n  ]\n}\n' "$USER" "$(hostname)" > config/nodes-tp1.local.json
# The kernels that an earlier visit of the start has compiled, if they are here.
[[ -d cache/cold || ! -d ~/memory-one-cpu/repo/cache/cold ]] || { mkdir -p cache && cp -r ~/memory-one-cpu/repo/cache/cold cache/cold; }
echo "$(date -u +%T) $(git log --oneline -1)"
$here/unit.sh $out/unit-memory.txt "$new" tests/test_prompt_memory.py -s
$here/unit.sh $out/unit-pool.txt "$new" tests/kernels/moe/test_expert_pool_prefill_plan.py
# The same change merged with the three other memory fixes of 2026-12-29.
git fetch -q origin exp/2026-12-29-memory-fixes-together && $here/unit.sh $out/unit-together.txt "$(git rev-parse FETCH_HEAD)" tests/test_prompt_memory.py tests/test_cpu_lists.py tests/kernels/moe/test_expert_pool_prefill_plan.py
grep -q "exit 0" $out/unit-memory.txt && grep -q "exit 0" $out/unit-pool.txt || { echo "a test failed, no boots"; exit 1; }
for boot in new-1 old-1 old-2 new-2; do
    mine || { echo "the hold names somebody else, stopped before $boot"; exit 3; }
    [[ -e $work/stop ]] && { echo "stopped before $boot"; exit 3; }
    kind=${boot%-*}; echo "$(date -u +%T) $boot"
    $here/boot.sh $boot "${!kind}" $out > $out/$boot.log 2>&1 || { echo "$boot failed: $(tail -3 $out/$boot/start.txt | cut -c1-300)"; exit 1; }
done
python3 $here/table.py $out | tee $out/table.txt
echo "$(date -u +%T) all done"

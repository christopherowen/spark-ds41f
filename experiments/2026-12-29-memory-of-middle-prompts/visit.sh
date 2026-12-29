#!/usr/bin/env bash
# Prompts of 1,000 to 4,095 tokens on one node with 64 KiB pages, about 30 minutes: visit.sh HOLDER   HOLDER is a word in this node's hold.
# Changes no setting under /proc or /sys. Works in ~/middle-prompts with a checkout and a container of its own; leaves the hold in place. Start:
#   mkdir -p ~/middle-prompts && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-memory-of-middle-prompts \
#     && git show FETCH_HEAD:experiments/2026-12-29-memory-of-middle-prompts/visit.sh > ~/middle-prompts/visit.sh \
#     && setsid -f bash ~/middle-prompts/visit.sh HOLDER > ~/middle-prompts/visit.txt 2>&1 < /dev/null
#
#   old   exp/2026-12-29-proven-for-candidate-91: candidate-91 r15 with what is proven for it
#   new   exp/2026-12-29-memory-changes-on-proven: the same with this branch, the memory of the start, the compile processes, the slot count of a
#         failed move and the buffers dropped when idle. Its starts have an empty kernel cache, for the compile processes; old starts use what it leaves.
# The unit tests ran before, on another node.
set -uo pipefail
holder=${1:?a word in the hold of this node}
work=~/middle-prompts main=~/projects/spark-ds41f out=~/middle-prompts/runs here=experiments/2026-12-29-memory-of-middle-prompts
old_branch=exp/2026-12-29-proven-for-candidate-91 new_branch=exp/2026-12-29-memory-changes-on-proven
mine() { [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *"$holder"* ]]; }
mine || { echo "the hold does not name $holder"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) >= 40 )) || { echo "less than 40 GiB of free disk"; exit 1; }
for layer in 1 14; do ls $main/cache/spark-ds41f/engram-*/engram-layer$layer-tp1-rank0-*.packed > /dev/null || { echo "no packed Engram file of layer $layer"; exit 1; }; done
docker image inspect spark-ds41f:exp-candidate-91-r12 > /dev/null 2>&1 || { echo "the image of r12 is not here"; exit 1; }
mkdir -p $out
[[ -d $work/repo/.git ]] || { git clone -q --shared --no-checkout $main $work/repo && git -C $work/repo remote set-url origin "$(git -C $main remote get-url origin)"; } || exit 1
cd $work/repo
git fetch -q origin exp/2026-12-29-memory-of-middle-prompts && git checkout -q --detach FETCH_HEAD || exit 1
git fetch -q origin $old_branch && old=$(git rev-parse ${OLD:-FETCH_HEAD}) && git fetch -q origin $new_branch && new=$(git rev-parse ${NEW:-FETCH_HEAD}) || exit 1
printf '{\n  "schema_version": 1,\n  "ssh_user": "%s",\n  "nodes": [\n    {"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}\n  ]\n}\n' "$USER" "$(hostname)" > config/nodes-tp1.local.json
echo "$(date -u +%T) $(git log --oneline -1); old $old, new $new"
for boot in new-1 old-1 new-2 old-2; do
    mine || { echo "the hold names somebody else, stopped before $boot"; exit 3; }
    [[ -e $work/stop ]] && { echo "stopped before $boot"; exit 3; }
    kind=${boot%-*}; [[ $kind == old ]] || sudo -n rm -rf cache/cold; echo "$(date -u +%T) $boot"
    $here/boot.sh $boot "${!kind}" $out > $out/$boot.log 2>&1 || { echo "$boot failed: $(tail -3 $out/$boot/start.txt | cut -c1-300)"; exit 1; }
done
python3 $here/table.py $out | tee $out/table.txt
echo "$(date -u +%T) all done"

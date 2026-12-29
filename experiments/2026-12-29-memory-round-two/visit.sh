#!/usr/bin/env bash
# Less memory for prompts of 1,000 to 4,095 tokens, and 1 GiB for a compile process, on the common tip; one Spark with 64 KiB pages, about 67 minutes:
#   visit.sh HOLDER END     HOLDER is a word in this node's hold, END (HHMM, UTC): no boot starts later than 14 minutes before it, old-2 25
# Changes no setting under /proc or /sys. Works in ~/memory-round-two with a checkout and a container of its own; leaves the hold in place. Start:
#   mkdir -p ~/memory-round-two && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-memory-round-two \
#     && git show FETCH_HEAD:experiments/2026-12-29-memory-round-two/visit.sh > ~/memory-round-two/visit.sh \
#     && setsid -f bash ~/memory-round-two/visit.sh HOLDER END > ~/memory-round-two/visit.txt 2>&1 < /dev/null
#
#   old   the common tip (OLD), 5,869 slots      new   the same with the changes of this branch (NEW, its own tip) and 58 more slots, 5,927
# old-1 and new-1 are first starts, with nothing in the kernel cache: they show what the compile processes gain. new-2 and old-2 start with new-1's kernels.
set -uo pipefail
holder=${1:?a word in the hold of this node} end=${2:?HHMM}
work=~/memory-round-two main=~/projects/spark-ds41f out=~/memory-round-two/runs here=experiments/2026-12-29-memory-round-two old=${OLD:-84301477269}
mine() { [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *"$holder"* ]]; }
left() { echo $(( $(date -u -d "${end:0:2}:${end:2:2}" +%s) - $(date +%s) )); }
mine || { echo "the hold does not name $holder"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) >= 40 )) || { echo "less than 40 GiB of free disk"; exit 1; }
for layer in 1 14; do ls $main/cache/spark-ds41f/engram-*/engram-layer$layer-tp1-rank0-*.packed > /dev/null || { echo "no packed Engram file of layer $layer"; exit 1; }; done
docker image inspect spark-ds41f:exp-candidate-91-r12 > /dev/null 2>&1 || { echo "the image of r12 is not here"; exit 1; }
mkdir -p $out
[[ -d $work/repo/.git ]] || { git clone -q --shared --no-checkout $main $work/repo && git -C $work/repo remote set-url origin "$(git -C $main remote get-url origin)"; } || exit 1
cd $work/repo && git fetch -q origin exp/2026-12-29-memory-round-two && git checkout -q --detach FETCH_HEAD && git cat-file -e $old && new=${NEW:-$(git rev-parse HEAD)} || exit 1
printf '{\n  "schema_version": 1,\n  "ssh_user": "%s",\n  "nodes": [\n    {"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}\n  ]\n}\n' "$USER" "$(hostname)" > config/nodes-tp1.local.json
echo "$(date -u +%T) $(git log --oneline -1); old $old, new $new"
theirs=5d2efb622d75b054c0f7507634691871b6d00d00  # prompts for the boot that follows this visit; without them old-2 is only shorter
mkdir -p ~/index-and-tiles; [[ -d ~/index-and-tiles/repo/.git ]] || { git clone -q --shared --no-checkout $main ~/index-and-tiles/repo && git -C ~/index-and-tiles/repo remote set-url origin "$(git -C $main remote get-url origin)"; }
( cd ~/index-and-tiles/repo && git fetch -q origin exp/2026-12-29-index-and-tiles-boot && git checkout -q --detach $theirs && experiments/2026-12-29-index-and-tiles-boot/prepare.sh ~/index-and-tiles ) || { echo "their prompts are not ready"; rm -f ~/index-and-tiles/prompts.json; }
for boot in old-1 new-1 new-2 old-2; do  # a stop half way still leaves one pair
    mine || { echo "the hold names somebody else, stopped before $boot"; exit 3; }
    [[ -e $work/stop ]] && { echo "stopped before $boot"; exit 3; }
    need=840; [[ $boot == old-2 ]] && need=1500; (( $(left) > need )) || { echo "no time for $boot"; break; }
    kind=${boot%-*} cold=; [[ $boot == *-1 ]] && cold=cold; echo "$(date -u +%T) $boot"
    timeout --signal=TERM $(( $(left) - 60 )) $here/boot.sh $boot "${!kind}" $out $cold > $out/$boot.log 2>&1 ||
        { echo "$boot failed: $(tail -3 $out/$boot/start.txt | cut -c1-300)"; docker logs --timestamps memory-round-two > $out/$boot/engine-failed.log 2>&1; docker rm -f memory-round-two > /dev/null 2>&1; break; }
done
python3 experiments/2026-12-29-memory-of-middle-prompts/table.py $out | tee $out/table.txt
python3 experiments/2026-12-29-proven-for-candidate-91/speeds.py $(ls $out/{old,new}-{1,2}/speed.json 2> /dev/null) | tee $out/speeds.txt
tail -n +1 $out/*/{beside,lengths}.txt
echo "$(date -u +%T) all done"

#!/usr/bin/env bash
# Less memory for prompts of 1,000 to 4,095 tokens, and 1 GiB for a compile process, on rounds four to six; one Spark with 64 KiB pages, about 50 minutes:
#   visit.sh HOLDER END     HOLDER is a word in this node's hold, END (HHMM, UTC): no boot starts later than 9 minutes before it (the speed alone), a first start 21
# Changes no setting under /proc or /sys. Works in ~/memory-round-two with a checkout and a container of its own; leaves the hold in place. Start:
#   mkdir -p ~/memory-round-two && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-round-seven \
#     && git show FETCH_HEAD:experiments/2026-12-29-memory-round-two/visit.sh > ~/memory-round-two/visit.sh \
#     && setsid -f bash ~/memory-round-two/visit.sh HOLDER END > ~/memory-round-two/visit.txt 2>&1 < /dev/null
#
#   old   rounds four to six (OLD), 5,869 slots      new   round seven (NEW, its own tip): the same with this change and 58 more slots, 5,927
# new-1 is a first start, with nothing in the kernel cache, and runs all recorded prompts and those with scores: the lowest memory with 58 more slots. The others start with its
# kernels. The first start of old was measured before (results/first-start-dgx4), and so was its lowest memory with these prompts (2026-12-29-window-blocks-and-freed-memory).
# With SEED=DIRECTORY, a kernel cache of this node that is only read, new-1 starts with a copy of it and is no first start.
set -uo pipefail
holder=${1:?a word in the hold of this node} end=${2:?HHMM}
work=~/memory-round-two main=~/projects/spark-ds41f out=~/memory-round-two/runs here=experiments/2026-12-29-memory-round-two old=${OLD:-8705c124767}
mine() { [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *"$holder"* ]]; }
left() { echo $(( $(date -u -d "${end:0:2}:${end:2:2}" +%s) - $(date +%s) )); }
mine || { echo "the hold does not name $holder"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) >= 40 )) || { echo "less than 40 GiB of free disk"; exit 1; }
for layer in 1 14; do ls $main/cache/spark-ds41f/engram-*/engram-layer$layer-tp1-rank0-*.packed > /dev/null || { echo "no packed Engram file of layer $layer"; exit 1; }; done
docker image inspect spark-ds41f:exp-candidate-91-r12 > /dev/null 2>&1 || { echo "the image of r12 is not here"; exit 1; }
mkdir -p $out
[[ -d $work/repo/.git ]] || { git clone -q --shared --no-checkout $main $work/repo && git -C $work/repo remote set-url origin "$(git -C $main remote get-url origin)"; } || exit 1
cd $work/repo && git fetch -q origin exp/2026-12-29-round-seven && git checkout -q --detach FETCH_HEAD && git cat-file -e $old && new=${NEW:-$(git rev-parse HEAD)} || exit 1
printf '{\n  "schema_version": 1,\n  "ssh_user": "%s",\n  "nodes": [\n    {"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}\n  ]\n}\n' "$USER" "$(hostname)" > config/nodes-tp1.local.json
echo "$(date -u +%T) $(git log --oneline -1); old $old, new $new"
if [[ -n ${SEED:-} && ! -e cache/cold ]]; then
    mkdir -p cache && cp -r "$SEED" cache/cold || exit 1
    echo "$(date -u +%T) kernel cache from $SEED: $(du -sh cache/cold | cut -f1), $(find cache/cold -type f | wc -l) files"
fi
declare -A parts=([new-1]="speed rest lengths" [old-2]="speed beside" [new-2]="speed beside lengths rest" [old-3]="speed beside")
for boot in new-1 old-2 new-2 old-3; do  # the memory of the 58 slots first; a stop after the second still leaves one pair
    mine || { echo "the hold names somebody else, stopped before $boot"; exit 3; }
    [[ -e $work/stop ]] && { echo "stopped before $boot"; exit 3; }
    kind=${boot%-*} cold=; [[ $boot == *-1 && -z ${SEED:-} ]] && cold=cold
    need=520; [[ $cold ]] && need=1260; (( $(left) > need )) || { echo "no time for $boot"; break; }
    echo "$(date -u +%T) $boot"
    timeout --signal=TERM $(( $(left) - 60 )) env END=$end PARTS="${parts[$boot]}" bash $here/boot.sh $boot "${!kind}" $out $cold > $out/$boot.log 2>&1 ||
        { echo "$boot failed: $(tail -3 $out/$boot/start.txt | cut -c1-300)"; docker logs --timestamps memory-round-two > $out/$boot/engine-failed.log 2>&1; docker rm -f memory-round-two > /dev/null 2>&1; [[ $boot == new-1 ]] || break; }  # a first start that the guard stops is a result; go on
done
python3 experiments/2026-12-29-memory-of-middle-prompts/table.py $out | tee $out/table.txt
python3 experiments/2026-12-29-proven-for-candidate-91/speeds.py $(ls $out/{old,new}-{1,2,3}/speed.json 2> /dev/null) | tee $out/speeds.txt
tail -n +1 $out/*/beside.txt $out/*/lengths.txt $out/*/summary.txt
grep -hE '_release_memory|_take_memory_back|stay without memory' $out/new-*/engine.log | cut -c1-260
echo "$(date -u +%T) all done"

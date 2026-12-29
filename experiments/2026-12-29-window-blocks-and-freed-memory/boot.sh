#!/usr/bin/env bash
# boot.sh DIRECTORY END   The shared window blocks and the freed memory on the proven changes: two boots of one Spark, about 30 minutes. END (HHMM, UTC): nothing runs after it.
#   boot 1, with no saved conversations: answers and speed with one and four requests; next turns
#   boot 2, the same engine started again: conversations from the drive; then the prompts that leave the least memory: eight rising lengths, three with scores,
#           nearly the full context and its next turn, just under 4,096 tokens right after 30,000; last the recorded prompts of 400 to 138,000 tokens
# Runs in a checkout of its own at ~/window-and-memory/repo, and only while the holder in ~/spark-hold.json names "window-and-memory" and no container
# runs. It touches no container but its own and does not write the hold. Needs the r12 image, one Spark's packed Engram files and 30 GiB of free disk.
set -uo pipefail
here=experiments/2026-12-29-window-blocks-and-freed-memory proven=experiments/2026-12-29-proven-for-candidate-91 name=spark-ds41f-window work=~/window-and-memory main=~/projects/spark-ds41f url=http://127.0.0.1:8000
clients=46cc49111f1 texts=917ff6c7bd0  # the client whose answers are recorded, and the documents its long prompts take
out=$(realpath -m "${1:?DIRECTORY}") end=${2:?END}; mkdir -p "$out" $work/kv; cd "$(dirname "$0")/../.." || exit 1
say() { echo "$(date -u +%T) $*" | tee -a "$out/boot.txt"; }
left() { echo $(( $(date -u -d "${end:0:2}:${end:2:2}" +%s) - $(date +%s) )); }
[[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"window-and-memory"* ]] || { say "the hold of this node does not name this work"; exit 1; }
[[ -z $(docker ps -q) ]] || { say "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
ls $main/cache/spark-ds41f/engram-*/*-tp1-rank0-*.packed > /dev/null || { say "one Spark's Engram files are missing"; exit 1; }
say "$(hostname), $(uname -r), $(git log -1 --format='%h %s'), $(df --output=avail -BG ~ | tail -1 | xargs) of disk free"
ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' \
    "$USER" "$(hostname)" "${ip:?this node is not in config/nodes.json}" > config/nodes-tp1.local.json
sudo -n rm -rf $work/arm $work/kv $work/client; mkdir -p $work/arm $work/kv $work/client
git archive HEAD:packages/spark_ds41 | tar -x -C $work/arm && mkdir $work/arm/vllm && docker run --rm --network none --entrypoint tar spark-ds41f:exp-candidate-91-r12 -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C $work/arm/vllm \
    && patch -s -p1 -d $work/arm/vllm < experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/0061-*.patch && git archive $texts docs | tar -x -C $work/client || exit 1
for f in 2026-12-28-memory-for-experts/client.py 2026-12-28-one-spark-gains/same.py; do git show "$clients:experiments/$f" > $work/client/${f##*/} || exit 1; done
for n in 2 3; do git show "$clients:experiments/2026-12-28-one-spark-gains/results/stack/base-$n/client.json" > "$out/recorded-$n.json" || exit 1; done
git show "$clients:experiments/2026-12-28-one-spark-gains/results/stack/base-0/client.json" | jq --slurpfile b "$out/recorded-2.json" '$b[0] + {groups: ($b[0].groups + [.groups[] | select(.name | startswith("edge"))])}' > "$out/recorded.json" || exit 1
spark() { bin/spark --cluster-config $here/boot.json "$@"; }

start() {  # start NAME
    local n; mkdir -p "$out/$1"
    for n in 1 2; do  # the first start of new kernels compiles them beside the loaded model, and the memory guard may stop it
        until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 1; done
        spark cluster start --apply --replace --change-shape --unqualified-shape > "$out/$1/start-$n.txt" 2>&1 && break
        docker logs --timestamps $name > "$out/$1/engine-start-$n.log" 2>&1
        say "$1: start $n failed: $(grep -m1 "ERROR\|FAIL\|refuse" "$out/$1/start-$n.txt" | cut -c1-400)"; [[ $n == 1 ]] || return 1
    done
    docker inspect $name --format '{{index .Config.Labels "spark.code"}}' > "$out/$1/code-label.txt" 2>&1
    say "$1 ready. $(grep -h -m1 '^ *code:' "$out/$1"/start-*.txt | tail -1)"
}
stop() {  # stop NAME
    docker logs --timestamps $name > "$out/$1/engine.log" 2>&1; say "$1: the engine still runs: $(docker ps -q --filter "name=^$name\$" | wc -l)"
    for unit in $(systemctl list-units --all --plain --no-legend '*memguard*' | awk '{print $1}'); do journalctl -u "$unit" --since "-45 min" --no-pager; done > "$out/$1/guard.txt" 2>&1  # before the stop, which ends the guard
    spark cluster stop --apply > "$out/$1/stop.txt" 2>&1
    say "$1: slots without memory $(grep -c 'stay without memory' "$out/$1/engine.log"), errors $(grep -cE ' ERROR |Traceback' "$out/$1/engine.log"), io_uring_submit failed $(grep -c 'io_uring_submit failed' "$out/$1/engine.log")"
}
client() {  # client NAME GROUPS
    ( cd $work/client && timeout $(( $(left) > 40 ? $(left) - 30 : 10 )) python3 client.py $url "$out/$1/client.json" "$2" ) > "$out/$1/client.txt" 2>&1
    say "$1, $2: $(tail -2 "$out/$1/client.txt" | xargs)"
    say "$1, answers against the recorded ones: $(python3 $work/client/same.py "$out/recorded.json" "$out/$1/client.json")"
}

(while sleep 0.5; do echo "$(date -u +%T) $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; done > "$out/available.txt") & sampler=$!
trap 'kill $sampler 2> /dev/null' EXIT
finish() {
    python3 $proven/speeds.py "$out"/recorded-{2,3}.json experiments/2026-12-29-second-boot/results/second/boot-{1,2}/client.json $(ls "$out"/boot-{1,2}/client.json 2> /dev/null) | tee "$out/speeds.txt"
    say "lowest memory available: $(sort -n -k2 "$out/available.txt" | head -1 | awk '{printf "%.2f GiB at %s", $2 / 1048576, $1}')"
    say "KV and slots: $(grep -hoE 'GPU KV cache size: [0-9,]+ tokens|global_slots=[0-9]+' "$out"/boot-1/engine.log | sort -u | xargs)"
    docker rm $name > /dev/null 2>&1; sudo -n rm -rf $work/kv; say DONE
}
start boot-1 || { finish; exit 1; }
client boot-1 straight,four
timeout 400 python3 $proven/next_turns.py first $url $work/client "$out/saved.json" > "$out/boot-1/next-turns.txt" 2>&1; say "next turns: exit $?"; cat "$out/boot-1/next-turns.txt"
sleep 3; stop boot-1
(( $(left) > 240 )) || { say "no time for the second boot"; finish; exit; }
start boot-2 || { finish; exit 1; }
timeout 300 python3 $proven/next_turns.py restarted $url "$out/saved.json" > "$out/boot-2/next-turns.txt" 2>&1; say "after the restart: exit $?"; cat "$out/boot-2/next-turns.txt"
timeout 200 python3 $here/lengths.py $url $work/client > "$out/boot-2/lengths.txt" 2>&1; say "rising lengths: exit $?"; cat "$out/boot-2/lengths.txt"
if (( $(left) > 480 )); then timeout $(( $(left) - 60 )) python3 experiments/2026-12-28-shared-kv-blocks/client.py $url "$out/boot-2/full.json" full > "$out/boot-2/full.txt" 2>&1; say "full context: exit $?, $(tail -2 "$out/boot-2/full.txt" | xargs)"; else say "no time for the full context"; fi
client boot-2 edge,mid,long,longer
stop boot-2; finish

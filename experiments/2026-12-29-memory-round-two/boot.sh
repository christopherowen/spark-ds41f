#!/usr/bin/env bash
# One boot on this node: boot.sh NAME COMMIT OUTDIR [cold]   cold: a first start, with nothing in the kernel cache
# Starts the engine with that commit's spark_ds41 and the two tokenizer files of vLLM patch 0061, records the lists of the CPUs ten times a second, then the
# PARTS in their order: speed, the recorded prose and code prompts with one and four requests; beside, prompts beside a running answer; rest, the other recorded prompts up to
# 138,000 tokens; lengths, rising lengths and prompts with the scores of their tokens, which leave the least memory. worst, the order of ../2026-12-29-slots-leave-room. Nothing runs after END (HHMM, UTC). Stops the engine. new-* has 58 slots more than old-*.
# START_ONLY=MINUTES: only the start and one request at a time for two minutes; then the engine serves others for MINUTES at most.
set -uo pipefail
name=$1 version=$2; out=$(realpath -m "$3")/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-29-memory-of-middle-prompts round=experiments/2026-12-29-memory-round-two engine=memory-round-two
profile=$round/tp1.json; [[ $name == new-* ]] && profile=$round/tp1-more.json  # 5,869 and 5,927 slots
profile=${PROFILE:-$profile}
clients=46cc49111f1bb572550451fb4a0324743195c0e5 texts=917ff6c7bd00e2726c737f31aed6adbd2b793660  # the client whose answers are recorded, and the documents it reads
seats=1a838a27a60ba41589c5a6b47c54c2f238e2a8f4  # its client, for the part seats
round4=51638348d4734e9532aa19d4a18b355d32f6f196  # its client's functions, for the part worst
for c in $clients $texts $round4; do git cat-file -e $c 2> /dev/null || git fetch -q origin $c || exit 1; done
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
sudo -n rm -rf cache/engine cache/kv
[[ ${4:-} == cold && -e cache/cold ]] && sudo -n mv cache/cold "cache/cold-before-$name-$(date -u +%H%M%S)"  # this checkout's own cache; the node's is not touched
mkdir -p "$out" cache/engine cache/cold cache/kv
git archive "$version:packages/spark_ds41" spark_ds41 | tar -x -C cache/engine && mkdir cache/engine/vllm || exit 1
docker run --rm --network none --entrypoint tar spark-ds41f:exp-candidate-91-r12 -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C cache/engine/vllm || exit 1
patch -s -p1 -d cache/engine/vllm < experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/0061-*.patch || exit 1
[[ $name == old-1 ]] || { python3 $here/marks.py cache/engine/spark_ds41/expert_slots/cache.py && python3 $round/moves.py cache/engine/spark_ds41/expert_slots/cache.py; } || exit 1  # the same lines in the log of every arm; old-1 runs exactly the commit
for _ in {1..60}; do (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )) && break; sleep 2; done
{ date -u +%FT%TZ; hostname; uname -r; echo "up since $(uptime -s) $(date +%Z)"; git rev-parse HEAD "$version"; cat /proc/sys/vm/percpu_pagelist_high_fraction; } > "$out/summary.txt"
python3 $here/watch.py "$out/lists.jsonl" 30 0.1 & watch=$!
trap 'kill $watch 2>/dev/null' EXIT
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code at $(date -u +%T)" | tee -a "$out/summary.txt"
docker logs --timestamps $engine > "$out/engine-start.log" 2>&1
python3 $round/start_numbers.py "$out/lists.jsonl" "$out/engine-start.log" "$(docker inspect -f '{{.State.StartedAt}}' $engine)" 2>&1 | tee -a "$out/summary.txt" "$out/start-numbers.txt"
journalctl -t spark-memguard --since "-30 min" --no-pager 2>/dev/null | tail -40 > "$out/guard.txt"
if [[ $code == 0 ]]; then
    for file in expert_slots/cache.py tilelang/prepare.py; do
        [[ $(docker exec $engine sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/$file | cut -c1-64) == $(sha256sum cache/engine/spark_ds41/$file | cut -c1-64) ]] ||
            { echo "the engine runs another $file" | tee -a "$out/summary.txt"; code=1; }
    done
fi
if [[ $code == 0 && -n ${START_ONLY:-} ]]; then
    ( mkdir -p cache/client && git archive $texts docs | tar -x -C cache/client && cd cache/client && git -C ../.. show $clients:experiments/2026-12-28-memory-for-experts/client.py > client.py && timeout 120 python3 client.py http://127.0.0.1:8000 "$out/one.json" straight ) > "$out/one.txt" 2>&1
    rm -f "$out/release"; echo "SERVING since $(date -u +%T); touch $out/release to stop it, or it stops by itself after ${START_ONLY} minutes" | tee -a "$out/summary.txt"
    for ((i = 0; i < 12 * START_ONLY; i++)); do [[ -e $out/release ]] && break; sleep 5; done; echo "released at $(date -u +%T)" | tee -a "$out/summary.txt"
elif [[ $code == 0 ]]; then
    python3 $here/threads.py $engine > "$out/threads-start.txt" 2>&1
    sudo -n rm -rf cache/client; mkdir cache/client && git archive $texts docs | tar -x -C cache/client
    git show $clients:experiments/2026-12-28-memory-for-experts/client.py > cache/client/client.py; git show $clients:experiments/2026-12-28-one-spark-gains/same.py > cache/client/same.py
    git show $clients:experiments/2026-12-28-one-spark-gains/results/stack/base-2/client.json > "$out/recorded-2.json"
    git show $clients:experiments/2026-12-28-one-spark-gains/results/stack/base-0/client.json | jq --slurpfile b "$out/recorded-2.json" '$b[0] + {groups: ($b[0].groups + [.groups[] | select(.name | startswith("edge"))])}' > "$out/recorded.json"
    room() { local n=$(( $(date -u -d "${END:0:2}:${END:2:2}" +%s) - $(date +%s) - 75 )); echo $(( n > 5 ? n : 5 )); }  # 75 s for the end of the boot
    recorded() {  # recorded FILE GROUPS: recorded prompts, their lowest memory and whether the answers are the recorded ones
        ( cd cache/client && timeout $(room) python3 client.py http://127.0.0.1:8000 "$out/$1.json" $2 ) > "$out/$1.txt" 2>&1 || code=1
        echo "$1 ($2): $(tail -2 "$out/$1.txt" | xargs), ended $(date -u +%T)" | tee -a "$out/summary.txt"; python3 cache/client/same.py "$out/recorded.json" "$out/$1.json" | tee -a "$out/summary.txt"
    }
    for part in ${PARTS:-speed beside}; do
        case $part in
        speed) recorded speed straight,four ;;
        rest) recorded rest mid,edge,long,longer ;;  # 400 to 3,500 tokens, 2,000 to 4,050 after 30,000, 41,400, 138,000
        beside) timeout $(room) python3 $round/while_answering.py http://127.0.0.1:8000 cache/client "$out/beside.json" 2>&1 | tee "$out/beside.txt" >> "$out/summary.txt" || code=1 ;;
        seats)  # ../2026-12-29-sixteen-requests: 1 to 16 requests at once, and a short question behind eight long answers
            git cat-file -e $seats 2> /dev/null || git fetch -q origin $seats; git show $seats:experiments/2026-12-28-one-spark-16-seats/client.py > cache/client/seats.py
            timeout $(room) python3 cache/client/seats.py http://127.0.0.1:8000 "$out/seats.json" ${GROUPS_OF:-c1,c4,c8,c16,behind} > "$out/seats.txt" 2>&1 || code=1; tail -1 "$out/seats.txt" | tee -a "$out/summary.txt" ;;
        worst)  # ../2026-12-29-slots-leave-room: the order that leaves the least memory, or only its parts WORST
            git show $round4:experiments/2026-12-29-round-four-boot/client.py | sed '/^def main():/,$d' > cache/client/round4.py; cp experiments/2026-12-29-slots-leave-room/worst.py cache/client/
            ( cd cache/client && LIMIT_S=$(room) FULL_CHARS=3328552 timeout $(room) python3 worst.py http://127.0.0.1:8000 "$out/worst.json" ${WORST:-} ) > "$out/worst.txt" 2>&1 || code=1
            tail -2 "$out/worst.txt" | tee -a "$out/summary.txt"; python3 cache/client/same.py "$out/recorded.json" "$out/worst.json" | tee -a "$out/summary.txt" ;;
        lengths) timeout $(room) python3 experiments/2026-12-29-window-blocks-and-freed-memory/lengths.py http://127.0.0.1:8000 cache/client > "$out/lengths.txt" 2>&1; tail -4 "$out/lengths.txt" >> "$out/summary.txt" ;;
        esac
    done
    python3 $here/threads.py $engine > "$out/threads-end.txt" 2>&1
fi
docker logs --timestamps $engine > "$out/engine.log" 2>&1
grep -E "process compile:|warm index:|on the lists|Prepared [0-9]+ TileLang|init engine|startup complete|stay without memory|KV cache size|memory_marks" "$out/engine.log" | cut -c1-330 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
docker rm -f $engine > /dev/null 2>&1
kill $watch 2>/dev/null
gzip -f "$out/lists.jsonl"
echo "boot $name done, exit $code"
exit $code

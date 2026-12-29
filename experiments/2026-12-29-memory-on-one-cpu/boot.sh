#!/usr/bin/env bash
# One boot on this node: boot.sh NAME COMMIT OUTDIR
# Starts the engine with that commit's spark_ds41 and an empty kernel cache, records the lists of the CPUs ten times a second, runs client.py, stops the engine.
set -uo pipefail
name=$1 version=$2; out=$(realpath -m "$3")/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-29-memory-on-one-cpu profile=$here/tp1.json engine=memory-one-cpu
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
sudo -n rm -rf cache/engine cache/cold cache/kv
mkdir -p "$out" cache/engine cache/cold cache/kv
git archive "$version:packages/spark_ds41/spark_ds41" | tar -x -C cache/engine || exit 1
python3 $here/marks.py cache/engine/expert_slots/cache.py || exit 1  # the same lines in the log of every arm
[[ $name == old-1 ]] && touch cache/kv/snapshot-wanted
for _ in {1..60}; do (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )) && break; sleep 2; done
{ date -u +%FT%TZ; hostname; uname -r; git rev-parse HEAD "$version"; cat /proc/sys/vm/percpu_pagelist_high_fraction; } > "$out/summary.txt"
python3 $here/watch.py "$out/lists.jsonl" 14 0.1 & watch=$!
trap 'kill $watch 2>/dev/null' EXIT
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code at $(date -u +%T)" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    for file in expert_slots/cache.py tilelang/prepare.py; do
        [[ $(docker exec $engine sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/$file | cut -c1-64) == $(sha256sum cache/engine/$file | cut -c1-64) ]] ||
            { echo "the engine runs another $file" | tee -a "$out/summary.txt"; code=1; }
    done
fi
if [[ $code == 0 ]]; then
    python3 $here/threads.py $engine > "$out/threads-start.txt" 2>&1
    timeout 300 python3 $here/client.py http://127.0.0.1:8000 "$out/client.json" 2>&1 | tee "$out/client.txt" || code=1
    python3 $here/threads.py $engine > "$out/threads-end.txt" 2>&1
fi
docker logs --timestamps $engine > "$out/engine.log" 2>&1
grep -E "process compile:|warm index:|on the lists|Prepared [0-9]+ TileLang|init engine|startup complete|stay without memory|KV cache size|memory_marks" "$out/engine.log" | cut -c1-330 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
kill $watch 2>/dev/null
gzip -f "$out/lists.jsonl"
if [[ -s cache/kv/snapshot.pickle ]]; then python3 -I $here/snapshot.py cache/kv/snapshot.pickle > "$out/snapshot.txt" 2>&1; fi
echo "boot $name done, exit $code"
exit $code

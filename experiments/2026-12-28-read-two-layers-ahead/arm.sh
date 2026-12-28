#!/usr/bin/env bash
# One boot on this node: arm.sh NAME MODE OUTDIR   (MODE "off": the patched code records nothing; else the file's name)
# Unpacks r10 with the recording patch, starts the engine, runs client.py, keeps the log, stops the engine.
set -uo pipefail
name=$1 mode=$2 out=$3/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-read-two-layers-ahead
profile=$here/record.json
BASE=3110838d417  # candidate-91 r10
mkdir -p "$out" cache/read-ahead-kv cache/route-log
rm -rf cache/read-ahead && mkdir -p cache/read-ahead/spark_ds41
git archive "$BASE:packages/spark_ds41/spark_ds41" | tar -x -C cache/read-ahead/spark_ds41 || exit 1
patch -s -d cache/read-ahead/spark_ds41 -p4 < $here/route_log.patch || exit 1
extra=extra; [[ $mode == off ]] && mode= extra=
echo "$mode" > cache/route-log/mode
while docker ps --format '{{.Names}}' | grep -q .; do echo "waiting for: $(docker ps --format '{{.Names}}' | xargs)"; sleep 10; done
if docker container inspect spark-ds41f > /dev/null 2>&1; then docker logs --timestamps spark-ds41f > "$out/replaced-container.log" 2>&1; fi
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
t0=$(date +%s)
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code after $(( $(date +%s) - t0 )) s" | tee "$out/summary.txt"
if [[ $code == 0 ]]; then
    docker exec spark-ds41f python3 -c "import spark_ds41, spark_ds41.route_log as r; print('runs', spark_ds41.__file__, 'recording', repr(r.MODE))" 2>&1 | tail -1 | tee -a "$out/summary.txt"
    docker exec spark-ds41f sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/expert_slots/cache.py | tee -a "$out/summary.txt"
    sha256sum cache/read-ahead/spark_ds41/expert_slots/cache.py | tee -a "$out/summary.txt"
    python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" $extra 2>&1 | tee "$out/client.txt"
fi
grep -E "MemAvailable" /proc/meminfo | tee -a "$out/summary.txt"
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "startup complete|memory_breakdown|KV cache size|total_slots|while nothing runs|expert_pool_timing|ERROR|Traceback" "$out/engine.log" | cut -c1-420 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
docker ps --format 'still running: {{.Names}}' | tee -a "$out/summary.txt"
[[ -n $mode ]] && sha256sum "cache/route-log/$mode.pkl" | tee -a "$out/summary.txt"
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"

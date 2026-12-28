#!/usr/bin/env bash
# One recording on this node: record.sh NAME MODE OUTDIR   (MODE: all, natural or off, see route_log.py in the patch)
# Unpacks r10 with the recording patch, starts the engine, runs client.py, keeps the log, stops the engine.
set -uo pipefail
name=$1 mode=$2 out=$3/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-better-draft-choice
profile=${PROFILE:-$here/record.json}
BASE=3110838d417  # candidate-91 r10
mkdir -p "$out" cache/better-drafts-kv cache/route-log
rm -rf cache/better-drafts && mkdir -p cache/better-drafts/spark_ds41
git archive "$BASE:packages/spark_ds41/spark_ds41" | tar -x -C cache/better-drafts/spark_ds41 || exit 1
patch -s -d cache/better-drafts/spark_ds41 -p4 < $here/route_log.patch || exit 1
[[ $mode == off ]] && mode=
echo "$mode" > cache/route-log/mode
[[ -n $mode ]] && rm -f "cache/route-log/$mode.pkl"
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
t0=$(date +%s)
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code after $(( $(date +%s) - t0 )) s" | tee "$out/summary.txt"
if [[ $code == 0 ]]; then
    docker exec spark-ds41f python3 -c "import spark_ds41.route_log as r; print('recording', repr(r.MODE))" 2>&1 | tail -1 | tee -a "$out/summary.txt"
    timeout 2400 python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" 2>&1 | tee "$out/client.txt"
fi
grep MemAvailable /proc/meminfo | tee -a "$out/summary.txt"
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "startup complete|memory_breakdown|KV cache size|total_slots|expert_pool_timing|ERROR|Traceback" "$out/engine.log" | cut -c1-420 | tail -30 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
[[ -n $mode ]] && mv "cache/route-log/$mode.pkl" "$out/" && sha256sum "$out/$mode.pkl" | tee -a "$out/summary.txt"
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"

#!/usr/bin/env bash
# One boot on this node: arm.sh NAME COMMIT DRAFTS GROUPS OUTDIR [record]
# Starts the engine with COMMIT's spark_ds41 and at most DRAFTS copied drafts a step, runs client.py, keeps the log and
# stops the engine. "record": with step_log.patch, for counters and routes, not for times.
set -uo pipefail
name=$1 commit=$2 drafts=$3 groups=$4 out=$5/$1 mode=${6:+$1}
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-long-copies
profile=$here/base.json
[[ $drafts == 15 ]] || profile=$here/copy$drafts.json
mkdir -p "$out" cache/long-copies-kv cache/step-log
sudo -n rm -f cache/long-copies-kv/kv_slots.bin
rm -rf cache/long-copies && mkdir -p cache/long-copies
git archive "$commit:packages/spark_ds41" spark_ds41 | tar -x -C cache/long-copies || exit 1
if [[ -n $mode ]]; then patch -s -d cache/long-copies/spark_ds41 -p4 < $here/step_log.patch || exit 1; fi
echo "$mode" > cache/step-log/mode
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
echo "$(date -u +%FT%TZ) commit $commit drafts $drafts groups $groups ${mode:+recording}" > "$out/summary.txt"
t0=$(date +%s)
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code after $(( $(date +%s) - t0 )) s" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    docker exec spark-ds41f sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/expert_slots/{cache.py,_reader.c} | cut -c1-16 | tee -a "$out/summary.txt"
    python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "startup complete|total_slots|ERROR|Traceback" "$out/engine.log" | cut -c1-420 | head -40 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
[[ -n $mode ]] && mv "cache/step-log/$mode.pkl" "$out/steps.pkl"
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"

#!/usr/bin/env bash
# One recording on this node: record.sh NAME OUTDIR MINUTES [CLIENT]   (MINUTES: when the client starts no further request; CLIENT: client.py or judged.py)
# The node's hold must name know-the-next-step. Unpacks r10 with route_log.patch, starts the engine in a container of its own, runs client.py, keeps the log, stops the engine.
set -uo pipefail
name=$1 out=$2/$1 until=$(( $(date +%s) + 60 * $3 )) c=know-the-next-step
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-29-know-the-next-step profile=experiments/2026-12-29-know-the-next-step/record.json
BASE=3110838d417  # candidate-91 r10
[[ $(jq -r .holder ~/spark-hold.json) == *know-the-next-step* ]] || { echo "the hold names somebody else"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
mkdir -p "$out" cache/kv cache/route-log
printf '{\n  "schema_version": 1,\n  "ssh_user": "%s",\n  "nodes": [\n    {"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}\n  ]\n}\n' "$USER" "$(hostname)" > config/nodes-tp1.local.json
rm -rf cache/engine && mkdir -p cache/engine/spark_ds41
git archive "$BASE:packages/spark_ds41/spark_ds41" | tar -x -C cache/engine/spark_ds41 || exit 1
patch -s -d cache/engine/spark_ds41 -p4 < $here/route_log.patch || exit 1
echo all > cache/route-log/mode; rm -f cache/route-log/all.*
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
t0=$(date +%s)
bin/spark --cluster-config $profile cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code after $(( $(date +%s) - t0 )) s" | tee "$out/summary.txt"
if [[ $code == 0 ]]; then
    docker exec $c python3 -c "import spark_ds41.route_log as r; print('recording', repr(r.MODE))" 2>&1 | tail -1 | tee -a "$out/summary.txt"
    timeout 3600 python3 $here/${4:-client.py} http://127.0.0.1:8000 "$out/client.json" "$until" 2>&1 | tee "$out/client.txt"
fi
grep MemAvailable /proc/meminfo | tee -a "$out/summary.txt"
docker logs --timestamps $c > "$out/engine.log" 2>&1
grep -E "startup complete|memory_breakdown|KV cache size|total_slots|ERROR|Traceback" "$out/engine.log" | cut -c1-420 | tail -30 >> "$out/summary.txt"
bin/spark --cluster-config $profile cluster stop --apply > "$out/stop.txt" 2>&1
mv cache/route-log/all.* "$out/" && ls -l "$out" | tee -a "$out/summary.txt"
echo "recording $name done: $(tail -1 "$out/client.txt" 2>/dev/null)"

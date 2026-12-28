#!/usr/bin/env bash
# One boot on this node: arm.sh NAME base|change GROUPS OUTDIR
# Starts the engine, runs client.py, keeps the log and stops the engine.
set -uo pipefail
name=$1 groups=$3 out=$4/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-start-kernels-before-reads
profile=$here/$2.json
mkdir -p "$out" cache/start-kernels-kv
sudo -n rm -f cache/start-kernels-kv/kv_slots.bin
BASE=${BASE:-3110838d417}  # the arm `base`: candidate-91 r10 unless another commit is given
rm -rf cache/start-kernels && mkdir -p cache/start-kernels/base
git archive "$BASE:packages/spark_ds41/spark_ds41" | tar -x -C cache/start-kernels/base || exit 1
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
date -u +%FT%TZ > "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    docker exec spark-ds41f sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/expert_slots/_reader.c | cut -c1-16 >> "$out/summary.txt"
    python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
    ps -eLo comm,psr,time | grep iou >> "$out/summary.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "expert_pool_timing|init engine|startup complete|memory_breakdown|global_slots" "$out/engine.log" | cut -c1-420 | tail -12 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"

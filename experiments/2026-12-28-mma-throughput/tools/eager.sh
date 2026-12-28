#!/usr/bin/env bash
# The engine without CUDA graphs, both builds of every matrix-multiply kernel timed on its own steps: eager.sh OUTDIR [GROUPS]
set -uo pipefail
out=$(realpath -m "$1"); cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-mma-throughput profile=$here/eager.json
mkdir -p "$out" cache/mma-kv ~/mma-throughput/eager; rm -f ~/mma-throughput/on
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?; echo "start exit $code"
if [[ $code == 0 ]]; then
    python3 $here/tools/steps.py http://127.0.0.1:8000 "$out/warm.json" short,p6k
    touch ~/mma-throughput/on
    python3 $here/tools/steps.py http://127.0.0.1:8000 "$out/steps.json" "${2:-short,p6k,c4,c8,p33k}"
    rm -f ~/mma-throughput/on
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
cp ~/mma-throughput/eager/pairs-*.json "$out"/ 2>/dev/null; ls "$out"

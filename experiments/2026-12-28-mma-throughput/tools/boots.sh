#!/usr/bin/env bash
# One boot of each profile in turn, the same requests on each: boots.sh OUTDIR PROFILE...   (e.g. off all all off)
set -uo pipefail
root=$(realpath -m "$1"); shift; cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-mma-throughput; i=0
for name in "$@"; do
    i=$((i + 1)); out=$root/$i-$name profile=$here/$name.json
    mkdir -p "$out" cache/mma-kv ~/mma-throughput/tilelang-$name
    until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 112 * 1048576 )); do sleep 2; done
    touch ~/mma-throughput/working
    bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
    code=$?; echo "$(date -u +%T) $i $name start exit $code"
    if [[ $code == 0 ]]; then
        python3 $here/tools/client.py http://127.0.0.1:8000 "$out/client.json" c1,c4,long > "$out/client.txt" 2>&1
        code=$?; echo "$(date -u +%T) $i $name client exit $code"
    fi
    docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
    bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
done

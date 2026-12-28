#!/usr/bin/env bash
# One boot on this node: arm.sh NAME PROFILE GROUPS OUTDIR
# Starts the engine, times the start, runs client.py, keeps the log and stops the engine.
set -uo pipefail
name=$1 groups=$3 out=$4/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-idle-expert-loads
profile=$here/$2.json
mkdir -p "$out" cache/idle-expert-loads-kv
BASE=5392aa579d8  # candidate-91 r7, without the change
rm -rf cache/idle-expert-loads && mkdir -p cache/idle-expert-loads/base
git archive "$BASE:packages/spark_ds41/spark_ds41" | tar -x -C cache/idle-expert-loads/base || exit 1
t0=$(date +%s.%N)
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape 2>&1 |
    while IFS= read -r line; do echo "$(date +%s.%N | cut -c1-14) $line"; done > "$out/start.txt"
code=${PIPESTATUS[0]}
echo "start exit $code after $(echo "$(date +%s.%N) - $t0" | bc) s" | tee "$out/summary.txt"
if [[ $code == 0 ]]; then
    python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "Loading weights took|Direct loader: weights|stay unread|experts in [0-9.]* s|while nothing runs|expert_pool_timing|Prepared expert file|init engine|startup complete|memory_breakdown" "$out/engine.log" | cut -c1-420 >> "$out/summary.txt"
head -1 "$out/engine.log" | cut -c1-31 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"

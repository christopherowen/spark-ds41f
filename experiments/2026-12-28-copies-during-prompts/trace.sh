#!/usr/bin/env bash
# Traces the GPU during prompts of 24K to 114K tokens: trace.sh NAME COMMIT|here OUTDIR [SECONDS]
# Needs SONAR, Sonar's checkout, for the prompts' text.
set -uo pipefail
name=$1 version=$2 seconds=${4:-45}; out=$(realpath -m "$3")/trace-$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-copies-during-prompts profile=$here/trace.json client=experiments/2026-12-28-two-chunks-a-layer/client.py
[[ $version == here ]] && version=HEAD
rm -rf cache/two-chunks/trace && mkdir -p "$out" cache/two-chunks/trace cache/two-chunks-kv cache/two-chunks-trace
sudo -n rm -f cache/two-chunks-kv/kv_slots.bin
git archive "$version:packages/spark_ds41/spark_ds41" | tar -x -C cache/two-chunks/trace || exit 1
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
{ date -u +%FT%TZ; git rev-parse HEAD "$version"; } > "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?; echo "start exit $code" | tee -a "$out/summary.txt"
N="docker exec spark-ds41f /nsys/target-linux-sbsa-armv8/nsys"
if [[ $code == 0 ]]; then
    export PYTHONPATH=${SONAR:?}
    python3 $client http://127.0.0.1:8000 "$out/warm.json" small > "$out/warm.txt" 2>&1
    timeout 60 $N start --session=step --sample=none --cpuctxsw=none --output=/trace/$name --force-overwrite=true
    python3 $client http://127.0.0.1:8000 "$out/traced.json" prompts,nowarm > "$out/traced.txt" 2>&1 & running=$!
    sleep "$seconds"
    timeout 400 $N stop --session=step 2>&1 | tail -1 | tr '\r' '\n' | tail -1
    wait $running; tail -4 "$out/traced.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
nsys export --type sqlite --force-overwrite true -o "$PWD/cache/two-chunks-trace/$name.sqlite" "$PWD/cache/two-chunks-trace/$name.nsys-rep" > /dev/null 2>&1
python3 $here/copies.py "cache/two-chunks-trace/$name.sqlite" 2>&1 | tee "$out/copies.txt"

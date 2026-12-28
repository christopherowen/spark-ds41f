#!/usr/bin/env bash
# Traces a few decode steps: trace.sh OUTDIR
set -uo pipefail
out=$1; cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-one-spark-step-time profile=$here/trace.json
mkdir -p "$out" cache/step-time-kv cache/step-time-trace
sudo -n rm -f cache/step-time-kv/kv_slots.bin
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?; echo "start exit $code"
N="docker exec spark-ds41f /nsys/target-linux-sbsa-armv8/nsys"
if [[ $code == 0 ]]; then
    python3 $here/client.py http://127.0.0.1:8000 "$out/warm.json" c1 > "$out/warm.txt" 2>&1; tail -4 "$out/warm.txt"
    for i in 1 2; do
        python3 $here/client.py http://127.0.0.1:8000 "$out/traced-$i.json" one-$i > "$out/traced-$i.txt" 2>&1 & client=$!
        sleep 6
        awk '/MemAvailable/{printf "available %.1f GiB\n", $2/1048576}' /proc/meminfo
        timeout 60 $N start --session=step --sample=none --cpuctxsw=none --output=/trace/step-$i --force-overwrite=true
        sleep 2.5
        timeout 200 $N stop --session=step 2>&1 | tail -1 | tr '\r' '\n' | tail -1
        wait $client; tail -2 "$out/traced-$i.txt"
    done
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
for f in cache/step-time-trace/step-*.nsys-rep; do nsys export --quiet --type sqlite --force-overwrite true -o "${f%.nsys-rep}.sqlite" "$f" > /dev/null 2>&1; done
ls -la cache/step-time-trace

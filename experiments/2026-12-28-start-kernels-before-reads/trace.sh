#!/usr/bin/env bash
# Traces a few decode steps with and without the change: trace.sh base|change OUTDIR
# The analysis and the wrapper are those of 2026-12-28-one-spark-step-time, at the commit named here.
set -uo pipefail
arm=$1 out=$2/trace-$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-start-kernels-before-reads profile=$here/trace-$arm.json
step=70f7c55a13b:experiments/2026-12-28-one-spark-step-time
rm -rf cache/start-kernels && mkdir -p "$out" cache/start-kernels/base cache/start-kernels-kv cache/start-kernels-trace
sudo -n rm -f cache/start-kernels-kv/kv_slots.bin
git archive ${BASE:-3110838d417}:packages/spark_ds41/spark_ds41 | tar -x -C cache/start-kernels/base || exit 1
for f in nsys-vllm client.py steps.py gaps.py; do git show "$step/$f" > cache/start-kernels/$f || exit 1; done
chmod +x cache/start-kernels/nsys-vllm
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?; echo "start exit $code"
N="docker exec spark-ds41f /nsys/target-linux-sbsa-armv8/nsys"
if [[ $code == 0 ]]; then
    python3 cache/start-kernels/client.py http://127.0.0.1:8000 "$out/warm.json" c1 > "$out/warm.txt" 2>&1; tail -4 "$out/warm.txt"
    for i in 1 2; do
        python3 cache/start-kernels/client.py http://127.0.0.1:8000 "$out/traced-$i.json" one-$i > "$out/traced-$i.txt" 2>&1 & client=$!
        sleep 6
        timeout 60 $N start --session=step --sample=none --cpuctxsw=none --output=/trace/$arm-$i --force-overwrite=true
        sleep 2.5
        timeout 200 $N stop --session=step 2>&1 | tail -1 | tr '\r' '\n' | tail -1
        wait $client; tail -2 "$out/traced-$i.txt"
    done
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
for i in 1 2; do nsys export --type sqlite --force-overwrite true -o "$PWD/cache/start-kernels-trace/$arm-$i.sqlite" "$PWD/cache/start-kernels-trace/$arm-$i.nsys-rep" > /dev/null 2>&1; done
python3 cache/start-kernels/steps.py cache/start-kernels-trace/$arm-[12].sqlite > "$out/steps.txt" 2>&1
python3 cache/start-kernels/gaps.py cache/start-kernels-trace/$arm-[12].sqlite > "$out/gaps.txt" 2>&1
cat "$out/steps.txt" "$out/gaps.txt"

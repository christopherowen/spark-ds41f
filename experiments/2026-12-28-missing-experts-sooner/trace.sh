#!/usr/bin/env bash
# Traces 2.5 s of decoding a prose answer and of a code answer: trace.sh NAME COMMIT|here OUTDIR
# The analysis of whole steps and the wrapper are those of 2026-12-28-one-spark-step-time, at the commit named here.
set -uo pipefail
name=$1 version=$2; out=$(realpath -m "$3")/trace-$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-missing-experts-sooner profile=$here/trace.json
step=70f7c55a13b:experiments/2026-12-28-one-spark-step-time
rm -rf cache/sooner-engine && mkdir -p "$out" cache/sooner-engine/spark_ds41 cache/sooner-kv cache/sooner-trace
sudo -n rm -f cache/sooner-kv/kv_slots.bin
[[ $version == here ]] && version=HEAD
git archive "$version:packages/spark_ds41/spark_ds41" | tar -x -C cache/sooner-engine/spark_ds41 || exit 1
for f in nsys-vllm client.py steps.py gaps.py; do git show "$step/$f" > cache/sooner-engine/$f || exit 1; done
chmod +x cache/sooner-engine/nsys-vllm
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?; echo "start exit $code"
N="docker exec spark-ds41f /nsys/target-linux-sbsa-armv8/nsys"
if [[ $code == 0 ]]; then
    python3 cache/sooner-engine/client.py http://127.0.0.1:8000 "$out/warm.json" c1 > "$out/warm.txt" 2>&1; tail -4 "$out/warm.txt"
    for i in prose code; do
        python3 $here/one.py http://127.0.0.1:8000 "$out/traced-$i.json" $i > "$out/traced-$i.txt" 2>&1 & client=$!
        sleep 6
        timeout 60 $N start --session=step --sample=none --cpuctxsw=none --output=/trace/$name-$i --force-overwrite=true
        sleep 2.5
        timeout 200 $N stop --session=step 2>&1 | tail -1 | tr '\r' '\n' | tail -1
        wait $client; tail -1 "$out/traced-$i.txt"
    done
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
for i in prose code; do nsys export --type sqlite --force-overwrite true -o "$PWD/cache/sooner-trace/$name-$i.sqlite" "$PWD/cache/sooner-trace/$name-$i.nsys-rep" > /dev/null 2>&1; done
export PYTHONPATH=cache/sooner-engine PYTHONDONTWRITEBYTECODE=1
for i in prose code; do
    echo "== $i"
    python3 cache/sooner-engine/steps.py cache/sooner-trace/$name-$i.sqlite 2>&1 | tee "$out/steps-$i.txt"
    python3 $here/arrival.py cache/sooner-trace/$name-$i.sqlite 2>&1 | tee "$out/arrival-$i.txt"
done

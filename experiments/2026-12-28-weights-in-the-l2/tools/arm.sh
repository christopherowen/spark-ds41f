#!/usr/bin/env bash
# One boot on this node: arm.sh NAME COMMIT GROUPS OUTDIR      the spark_ds41 of COMMIT, timed by client.py
#                        arm.sh NAME COMMIT trace OUTDIR       the same under nsys: steps.txt, gaps.txt, readers.txt
# Starts the engine, runs the client, keeps the log and stops the engine. client.py is that of 2026-12-28-start-kernels-before-reads, the
# analysis of steps that of 2026-12-28-one-spark-step-time, each at the commit named here.
set -uo pipefail
name=$1 commit=$2 groups=$3 out=$(mkdir -p "$4/$1" && realpath "$4/$1")
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-weights-in-the-l2 work=$PWD/cache/weights-in-the-l2 profile=$here/one.json
client=0f10e47038a:experiments/2026-12-28-start-kernels-before-reads step=70f7c55a13b:experiments/2026-12-28-one-spark-step-time
[[ $groups == trace ]] && profile=$here/one-traced.json
mkdir -p "$work"/{kv,trace,step}; rm -rf "$work/package"; mkdir "$work/package"
sudo -n rm -f "$work/kv/kv_slots.bin"
git archive "$commit:packages/spark_ds41/spark_ds41" | tar -x -C "$work/package" || exit 1
git show "$client/client.py" > "$work/client.py" || exit 1
for f in nsys-vllm client.py steps.py gaps.py; do git show "$step/$f" > "$work/step/$f" || exit 1; done
chmod +x "$work/step/nsys-vllm"
touch ~/weights-in-the-l2/working
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
{ date -u +%FT%TZ; hostname; git rev-parse "$commit"; } > "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?; echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 && $groups != trace ]]; then
    python3 "$work/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
elif [[ $code == 0 ]]; then
    N="docker exec spark-ds41f /nsys/target-linux-sbsa-armv8/nsys"
    python3 "$work/step/client.py" http://127.0.0.1:8000 "$out/warm.json" c1 > "$out/warm.txt" 2>&1; tail -2 "$out/warm.txt"
    for i in 1 2; do
        python3 "$work/step/client.py" http://127.0.0.1:8000 "$out/traced-$i.json" one-$i > "$out/traced-$i.txt" 2>&1 & c=$!
        sleep 6
        timeout 60 $N start --session=step --sample=none --cpuctxsw=none --output=/trace/$name-$i --force-overwrite=true
        sleep 2.5
        timeout 200 $N stop --session=step 2>&1 | tail -1 | tr '\r' '\n' | tail -1
        wait $c; tail -2 "$out/traced-$i.txt"
    done
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "expert_pool_timing|l2_prefetch|init engine|startup complete|global_slots" "$out/engine.log" | cut -c1-420 | tail -14 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
if [[ $code == 0 && $groups == trace ]]; then
    for i in 1 2; do nsys export --type sqlite --force-overwrite true -o "$work/trace/$name-$i.sqlite" "$work/trace/$name-$i.nsys-rep" > /dev/null 2>&1; done
    python3 "$work/step/steps.py" "$work"/trace/"$name"-[12].sqlite > "$out/steps.txt" 2>&1
    python3 "$work/step/gaps.py" "$work"/trace/"$name"-[12].sqlite > "$out/gaps.txt" 2>&1
    python3 "$here/tools/readers.py" "$work/step/steps.py" "$work"/trace/"$name"-[12].sqlite > "$out/readers.txt" 2>&1
    cat "$out/steps.txt" "$out/readers.txt"
fi
touch ~/weights-in-the-l2/working
echo "arm $name done"

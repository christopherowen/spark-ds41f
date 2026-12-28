#!/usr/bin/env bash
# The requests of trace.sh without nsys, with the host times of each layer: control.sh OUTDIR
set -uo pipefail
out=$1; cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-one-spark-step-time profile=$here/control.json
mkdir -p "$out" cache/step-time-kv cache/step-time-trace
sudo -n rm -f cache/step-time-kv/kv_slots.bin
rm -rf cache/step-time && mkdir -p cache/step-time && cp -r packages/spark_ds41/spark_ds41 cache/step-time/ && cp $here/layer_log.py cache/step-time/spark_ds41/
sed -i -e 's/self\._mod = _native\.load()/self._mod = layer_log.wrap(_native.load())/' -e 's/plan\.run(/layer_log.run(plan)(/' -e 's/plan\.run_routed(/layer_log.run(plan, "run_routed")(/' \
    -e 's/t_host0 = time\.perf_counter_ns()/t_host0 = layer_log.synced()/' -e 's/^from spark_ds41 import prompt_memory$/&\nfrom spark_ds41 import layer_log/' cache/step-time/spark_ds41/expert_slots/cache.py
grep -c layer_log cache/step-time/spark_ds41/expert_slots/cache.py
sudo -n rm -f cache/step-time-trace/layers.jsonl
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?; echo "start exit $code"
if [[ $code == 0 ]]; then
    python3 $here/client.py http://127.0.0.1:8000 "$out/warm.json" c1 > "$out/warm.txt" 2>&1; tail -4 "$out/warm.txt"
    for i in 1 2; do
        python3 $here/client.py http://127.0.0.1:8000 "$out/traced-$i.json" one-$i > "$out/traced-$i.txt" 2>&1; tail -2 "$out/traced-$i.txt"
    done
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
ls -la cache/step-time-trace

#!/usr/bin/env bash
# record.sh OUTDIR [SECONDS1 SECONDS2 SECONDS4]: the recording on this node, whose hold must name names-while-a-layer-waits. SECONDS: how long one, two and four requests at a time are asked.
# First the unit tests with the GPU in the image; a failure there ends it before the engine starts. Then a boot, client.py, and a stop of the container that it started.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-29-names-while-a-layer-waits c=names-while-a-layer-waits out=$(realpath -m "$1"); shift
image=$(python3 -c "import json; print(json.load(open('experiments/2026-12-27-candidate-91/tp1.json'))['set']['container']['image'])")
ours() { [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *$c* ]] || { echo "the hold names somebody else"; exit 1; }; }
free() { until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done; }
ours
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
[[ -z $(git status --porcelain --untracked-files=no) ]] || { echo "the checkout is not clean"; exit 1; }
mkdir -p "$out" cache/kv cache/jit/names-ahead cache/names-ahead && touch cache/jit/names-ahead/mode  # the tests run with the recorder switched on
git rev-parse HEAD > "$out/commit.txt"
rm -rf cache/engine && mkdir -p cache/engine/spark_ds41 && git archive HEAD:packages/spark_ds41/spark_ds41 | tar -x -C cache/engine/spark_ds41 || exit 1
rm -f cache/names-ahead/*; free
docker run --rm --name $c-unit --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 60g --memory-swap 60g \
    -v "$PWD/cache/engine/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/packages/spark_ds41/tests:/t/tests:ro" -v "$PWD/cache/jit:/cache" -w /t \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute -e OMP_NUM_THREADS=8 --entrypoint python3 \
    "$image" -m pytest -p no:cacheprovider -q -rs tests/test_names_ahead.py > "$out/unit.txt" 2>&1
code=$?; tail -5 "$out/unit.txt"
[[ $code == 0 ]] && grep -q "^6 passed" "$out/unit.txt" || { echo "unit tests: exit $code, no boot"; exit 1; }
touch cache/names-ahead/mode cache/names-ahead/off; free; ours
t0=$(date +%s)
bin/spark --cluster-config $here/record.json cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?; echo "start exit $code after $(( $(date +%s) - t0 )) s" | tee "$out/summary.txt"
if [[ $code == 0 ]]; then
    grep MemAvailable /proc/meminfo | tee -a "$out/summary.txt"
    timeout 1800 python3 $here/client.py http://127.0.0.1:8000 "$out/client.json" cache/names-ahead/off "$@" 2>&1 | tee "$out/client.txt"
fi
grep MemAvailable /proc/meminfo | tee -a "$out/summary.txt"
docker logs --timestamps $c > "$out/engine.log" 2>&1
grep -E "names_ahead|startup complete|KV cache size|total_slots|ERROR|Traceback" "$out/engine.log" | cut -c1-600 | tail -40 >> "$out/summary.txt"
bin/spark --cluster-config $here/record.json cluster stop --apply > "$out/stop.txt" 2>&1; echo "stop exit $?" | tee -a "$out/summary.txt"
mv cache/names-ahead/{steps,routes}.pkl "$out/" && ls -l "$out/"*.pkl | tee -a "$out/summary.txt"

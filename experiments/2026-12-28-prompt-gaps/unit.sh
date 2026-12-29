#!/usr/bin/env bash
# unit.sh NAME COMMIT OUTFILE [PYTEST ARGUMENTS]: the unit tests of a commit's spark_ds41 in the image. No engine may run.
# READER=COMMIT takes the native reader of another commit, to see a test fail without its fix.
set -uo pipefail
name=$1 version=$2 out=$(realpath -m "$3"); shift 3
cd "$(git rev-parse --show-toplevel)"; mkdir -p "$(dirname "$out")" cache/unit-jit
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
tree=$PWD/cache/unit-$name; rm -rf "$tree"; mkdir -p "$tree"; git archive "$version" packages/spark_ds41 | tar -x -C "$tree" || exit 1
reader=packages/spark_ds41/spark_ds41/expert_slots/_reader.c
[[ -z ${READER:-} ]] || git show "$READER:$reader" > "$tree/$reader" || exit 1
(( $# )) || set -- tests/test_native_reader_failures.py tests/test_expert_guess.py tests/kernels/moe/test_expert_pool_fast_decode.py \
    tests/kernels/moe/test_expert_pool_optimizations.py tests/kernels/moe/test_expert_pool_prefill_plan.py tests/v1/core/test_prefill_layer_segments.py \
    tests/test_cluster_features.py tests/models/test_deepseek_v4_1_layer_segments.py
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 105 * 1048576 )); do sleep 2; done
docker run --rm --name prompt-gaps-unit --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
    --memory 100g --memory-swap 100g -v "$tree/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$tree/packages/spark_ds41/spark_ds41:/t/spark_ds41:ro" -v "$tree/packages/spark_ds41/tests:/t/tests:ro" \
    -v "$PWD/cache/unit-jit:/cache" -v "$PWD/experiments/2026-12-28-prompt-gaps:/e:ro" -w /t \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute -e OMP_NUM_THREADS=8 \
    --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" ${SCRIPT:--m pytest -p no:cacheprovider -q --maxfail=20} "$@" > "$out" 2>&1
code=$?; echo "exit $code" >> "$out"; echo "$(date -u +%T) $(basename "$out"): $(tail -2 "$out" | xargs)"; exit $code

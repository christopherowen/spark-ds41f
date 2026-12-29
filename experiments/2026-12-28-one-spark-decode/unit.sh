#!/usr/bin/env bash
# unit.sh STEP OUTFILE [PYTEST ARGUMENTS]: the unit tests of a step (steps.txt) in the image. No engine may run.
set -uo pipefail
step=$1 out=$(realpath "$2"); shift 2
cd "$(git rev-parse --show-toplevel)"
source=$(awk -v s="$step" '$1==s{print $2}' experiments/2026-12-28-one-spark-decode/steps.txt); [[ -n $source ]] || { echo "unknown step $step"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
# Without arguments: the tests of the files that the steps change. The complete set is `tests/kernels/moe tests/v1/spec_decode` besides.
(( $# )) || set -- tests/test_native_reader_failures.py tests/test_expert_guess.py tests/kernels/moe/test_expert_pool_fast_decode.py \
    tests/kernels/moe/test_expert_pool_optimizations.py tests/kernels/moe/test_tp12_vision_and_mem.py tests/models/deepseek_v4_1/test_expert_hotlist_and_fast_lookahead.py
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
tree=cache/one-spark-decode/unit-$step; rm -rf "$tree"; mkdir -p "$tree" cache/one-spark-decode-jit
git archive "$source" packages/spark_ds41 | tar -x -C "$tree" || exit 1
docker run --rm --name one-spark-decode-unit --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
    --memory 100g --memory-swap 100g -v "$PWD/$tree/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$PWD/$tree/packages/spark_ds41/spark_ds41:/t/spark_ds41:ro" -v "$PWD/$tree/packages/spark_ds41/tests:/t/tests:ro" -v "$PWD/cache/one-spark-decode-jit:/cache" -w /t -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute -e OMP_NUM_THREADS=8 --entrypoint python3 \
    "${IMAGE:-spark-ds41f:exp-candidate-91-r6}" -m pytest -p no:cacheprovider -q --maxfail=30 "$@" > "$out" 2>&1
code=$?; echo "exit $code" | tee -a "$out"; tail -30 "$out"; exit $code

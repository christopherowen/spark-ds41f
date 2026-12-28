#!/usr/bin/env bash
# unit.sh COMMIT OUTFILE [TESTS...]: tests of a commit with its own package, which is also mounted beside them, where one test reads its source. No engine may run.
set -uo pipefail
commit=$1 out=$(realpath "$2"); shift 2
cd "$(git rev-parse --show-toplevel)"
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( $# )) || set -- tests/v1/spec_decode tests/kernels/moe/test_expert_pool_fast_decode.py tests/kernels/moe/test_expert_pool_optimizations.py tests/kernels/moe/test_tp12_vision_and_mem.py \
    tests/models/deepseek_v4_1/test_expert_hotlist_and_fast_lookahead.py tests/test_expert_guess.py tests/test_native_reader_failures.py
tree=$PWD/cache/draft-price-unit; rm -rf "$tree"; mkdir -p "$tree" cache/draft-price-jit; git archive "$commit" packages/spark_ds41 | tar -x -C "$tree" || exit 1
p=$tree/packages/spark_ds41
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
docker run --rm --name draft-price-unit --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 100g --memory-swap 100g \
    -v "$p/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$p/spark_ds41:/t/spark_ds41:ro" -v "$p/tests:/t/tests:ro" -v "$PWD/cache/draft-price-jit:/cache" -w /t \
    -e PYTHONSAFEPATH=1 -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute -e OMP_NUM_THREADS=8 \
    --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r10}" -m pytest -p no:cacheprovider -q --maxfail=40 "$@" > "$out" 2>&1
echo "exit $?: $(tail -1 "$out")"; rm -rf "$tree"

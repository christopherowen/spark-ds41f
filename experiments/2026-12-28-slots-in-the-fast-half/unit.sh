#!/usr/bin/env bash
# unit.sh OUTFILE [PYTEST ARGUMENTS]: unit tests of the checked-out spark_ds41 in the image. No engine may run.
set -uo pipefail
out=$(realpath -m "$1"); shift
cd "$(git rev-parse --show-toplevel)"
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( $# )) || set -- tests/test_memory_halves.py tests/test_prompt_memory.py tests/kernels/moe/test_expert_pool_prefill_plan.py \
    tests/kernels/moe/test_deepseek_v41_expert_slots.py tests/kernels/moe/test_expert_pool_optimizations.py
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
mkdir -p cache/fast-half-jit "$(dirname "$out")"
docker run --rm --name fast-half-unit --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
    --memory 40g --memory-swap 40g -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$PWD/packages/spark_ds41/tests:/t/tests:ro" -v "$PWD/cache/fast-half-jit:/cache" -w /t -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute -e OMP_NUM_THREADS=8 -v "$PWD/experiments/2026-12-28-slots-in-the-fast-half:/e:ro" \
    --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" /e/guard.py 100 8 -- python3 -m pytest -p no:cacheprovider -q --maxfail=20 "$@" > "$out" 2>&1
code=$?
echo "exit $code" | tee -a "$out"; grep -v "TileLang:tile" "$out" | tail -"${LINES_SHOWN:-40}"
exit $code

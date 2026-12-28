#!/usr/bin/env bash
# The checked-out spark_ds41 in the engine's image, without an engine:
#   run.sh OUTFILE heights ROUNDS ROWS[,ROWS...]      run.sh OUTFILE unit [PYTEST ARGUMENTS]
set -uo pipefail
out=$(realpath -m "$1") what=$2; shift 2
cd "$(git rev-parse --show-toplevel)"; mkdir -p "$(dirname "$out")" cache/tall-jit
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
if [[ $what == heights ]]; then set -- /e/heights.py "$@"
else (( $# )) || set -- tests/kernels/moe/test_deepseek_v41_tilelang_moe.py tests/kernels/moe/test_tilelang_moe_column_strips.py; set -- -m pytest -p no:cacheprovider -q "$@"; fi
docker run --rm --name tall-kernels --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --memory 100g --memory-swap 100g --security-opt seccomp=unconfined \
    -v "$PWD/experiments/2026-12-28-tall-prompt-kernels:/e:ro" -v "$PWD/packages/spark_ds41/tests:/t/tests:ro" -w /t \
    -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/cache/tall-jit:/cache" \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e VLLM_PLUGINS= -e XDG_CACHE_HOME=/cache/xdg -e TILELANG_CACHE_DIR=/cache/tilelang \
    -e CUDA_CACHE_PATH=/cache/nv-compute -e OMP_NUM_THREADS=8 --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r6}" "$@" > "$out" 2>&1
echo "exit $?" >> "$out"; grep -v "TileLang:tile" "$out" | tail -"${LINES_SHOWN:-40}"

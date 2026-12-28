#!/usr/bin/env bash
# A script of this folder, or pytest, in the image with the checked-out spark_ds41: run.sh OUT.txt SCRIPT.py [args] | -m pytest ...
set -uo pipefail
out=$(realpath -m "$1"); shift
cd "$(git rev-parse --show-toplevel)"
mkdir -p "$(dirname "$out")" ~/two-pass-head/jit ~/two-pass-head/inputs
snapshot=$(ls -d ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*/ | head -1)
docker run --rm --name two-pass-head --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --memory 100g --memory-swap 100g \
    -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$PWD/packages/spark_ds41/tests:/t/tests:ro" -v "$PWD/experiments/2026-12-28-two-pass-head:/t/here" \
    -v "$HOME/two-pass-head/jit:/cache" -v "$HOME/two-pass-head/inputs:/head-inputs:ro" -v "$HOME/.cache/huggingface/hub:/hub:ro" -w /t/here \
    -e DS41F_SNAPSHOT="/hub/${snapshot#*hub/}" -e PYTHONPATH=/t/here:/opt/spark-ds41f/candidate/vllm -e PYTHONDONTWRITEBYTECODE=1 \
    -e HF_HUB_OFFLINE=1 -e VLLM_DS41_KERNEL_BACKEND=tilelang -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute \
    -e OMP_NUM_THREADS=8 --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r6}" "$@" > "$out" 2>&1
code=$?; echo "exit $code" >> "$out"; tail -"${TAIL:-60}" "$out"; exit $code

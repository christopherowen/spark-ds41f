#!/usr/bin/env bash
# The probe of the copy queue in the engine's image, without an engine: run.sh OUTFILE
set -uo pipefail
out=$(realpath -m "$1"); cd "$(git rev-parse --show-toplevel)"; mkdir -p "$(dirname "$out")"
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
docker run --rm --name copy-queue --gpus all --network none --ipc host --ulimit memlock=-1:-1 --memory 16g \
    -v "$PWD/experiments/2026-12-28-copies-during-prompts:/e:ro" --entrypoint bash spark-ds41f:exp-candidate-91-r6 -c '
    grep -hn -B9 -A2 "cudaMemcpyFlagPreferOverlapWithCompute =" /usr/local/cuda/include/driver_types.h
    nvcc -O3 -std=c++17 -arch=native /e/copy_queue.cu -o /tmp/copy_queue && /tmp/copy_queue' > "$out" 2>&1
echo "exit $?" | tee -a "$out"; cat "$out"

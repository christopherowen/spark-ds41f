#!/usr/bin/env bash
# chain_queue.cu in the engine's image, without an engine, under a minute: probe.sh OUTFILE. The caller's hold covers the node.
set -uo pipefail
out=$(realpath -m "$1"); cd "$(git rev-parse --show-toplevel)"; mkdir -p "$(dirname "$out")"
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
timeout 170 docker run --rm --name late-copies-probe --gpus all --network none --memory 40g --memory-swap 40g -v "$PWD/experiments/2026-12-29-late-copies:/e:ro" --entrypoint bash \
    "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" -c 'nvcc -O3 -std=c++17 -arch=native /e/chain_queue.cu -o /tmp/q && CUDA_DEVICE_MAX_CONNECTIONS=32 /tmp/q && CUDA_DEVICE_MAX_CONNECTIONS=8 /tmp/q' > "$out" 2>&1
code=$?; echo "exit $code" >> "$out"; exit $code

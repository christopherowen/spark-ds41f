#!/usr/bin/env bash
# The probes in the engine's image, without an engine: run.sh OUTFILE [PROBE...]
# ARGS: those of prompt_weights.py. copy_queue, copy_rate, slot_memory (seconds each) and prompt_weights.py (compiles two kernels the first time, then a minute).
set -uo pipefail
out=$(realpath -m "$1"); shift; cd "$(git rev-parse --show-toplevel)"; mkdir -p "$(dirname "$out")" cache/copies-jit
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( $# )) || set -- slot_memory copy_rate prompt_weights.py
file=$(dirname "$out")/probe-file; dd if=/dev/urandom of="$file" bs=1M count=64 conv=fsync status=none
docker run --rm --name copy-probes --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --memory 60g --memory-swap 60g \
    --security-opt seccomp=unconfined --security-opt label=disable -v "$PWD/experiments/2026-12-28-copies-during-prompts:/e:ro" -v "$file:/probe-file:ro" \
    -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/cache/copies-jit:/cache" \
    -e PYTHONDONTWRITEBYTECODE=1 -e ARGS="${ARGS:-12}" -e HF_HUB_OFFLINE=1 -e VLLM_PLUGINS= -e XDG_CACHE_HOME=/cache/xdg -e TILELANG_CACHE_DIR=/cache/tilelang \
    -e CUDA_CACHE_PATH=/cache/nv-compute -e OMP_NUM_THREADS=8 --entrypoint bash "${IMAGE:-spark-ds41f:exp-candidate-91-r6}" -c '
    for probe; do
        echo "== $probe"
        if [[ $probe == *.py ]]; then python3 "/e/$probe" ${ARGS:-12}
        else nvcc -O3 -std=c++17 -arch=native "/e/$probe.cu" -o "/tmp/$probe" -lcuda && "/tmp/$probe" /probe-file; fi
        echo "$probe: exit $?"
    done' probes "$@" > "$out" 2>&1
echo "exit $?" >> "$out"; rm -f "$file"; cat "$out"

#!/usr/bin/env bash
# Run unit tests, or with SCRIPT=1 a script, with the checked-out spark_ds41 in the image:
#   unit.sh OUT.txt [pytest args]        SCRIPT=1 unit.sh OUT.txt SCRIPT.py [args]
set -uo pipefail
out=$(realpath -m "$1"); shift
cd "$(git rev-parse --show-toplevel)"
mkdir -p "$(dirname "$out")" cache/memory-jit
run=(-m pytest -p no:cacheprovider -q --maxfail=20)
[[ ${SCRIPT:-0} == 1 ]] && run=()
docker run --rm --name memory-for-experts-unit --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --memory 100g --memory-swap 100g \
    -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$PWD/packages/spark_ds41/tests:/t/tests:ro" -v "$PWD/experiments/2026-12-28-memory-for-experts:/t/here:ro" \
    -v "$PWD/cache/memory-jit:/cache" -v "${HUB:-$HOME/.cache/huggingface/hub}:/hub:ro" -w /t \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute \
    -e OMP_NUM_THREADS=8 --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r6}" "${run[@]}" "$@" > "$out" 2>&1
echo "exit $?" | tee -a "$out"; tail -40 "$out"

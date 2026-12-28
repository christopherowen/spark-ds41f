#!/usr/bin/env bash
# Unit tests with a package of setup.sh in the image, on one node: PKG=last unit.sh OUT.txt [pytest args]
set -uo pipefail
out=$(realpath -m "$1"); shift
cd "$(git rev-parse --show-toplevel)"
mkdir -p "$(dirname "$out")" cache/unit-jit
docker run --rm --name prompt-plan-unit --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --memory 100g --memory-swap 100g \
    -v "$(realpath ../pkg)/${PKG:-last}:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$PWD/packages/spark_ds41/tests:/t/tests:ro" -v "$PWD/cache/unit-jit:/cache" \
    -v "${HUB:-$HOME/.cache/huggingface/hub}:/hub:ro" -w /t \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute \
    -e OMP_NUM_THREADS=8 --entrypoint python3 spark-ds41f:exp-candidate-91-r12 \
    -m pytest -p no:cacheprovider -q --maxfail=20 "$@" > "$out" 2>&1
echo "exit $?" | tee -a "$out"; tail -40 "$out"

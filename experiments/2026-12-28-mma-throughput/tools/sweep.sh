#!/usr/bin/env bash
# sweep.py in the image, alone on the node: sweep.sh OUTDIR (reads ~/mma-throughput/served-*.json)
set -euo pipefail
out=$(realpath -m "$1"); mkdir -p "$out"; cd "$(git rev-parse --show-toplevel)"
docker run --rm --name mma-sweep --gpus all --ipc host --network none --ulimit memlock=-1:-1 --memory 100g -w /b \
    -v "${PACKAGE:-$PWD/packages/spark_ds41/spark_ds41}:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/experiments/2026-12-28-mma-throughput/tools:/b:ro" \
    -v "$HOME/mma-throughput/tilelang:/c/tilelang" -v "$HOME/mma-throughput:/mma:ro" -v "$out:/out" \
    -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e PYTHONDONTWRITEBYTECODE=1 -e TILELANG_CACHE_DIR=/c/tilelang -e MMA_OUT=/out/sweep -e MMA_TIME=1 -e MMA_COMPARE=2 -e MMA_SHAPES=99 -e MMA_NULL -e SWEEP_ONLY \
    --entrypoint python3 "${IMAGE:-$(jq -r .set.container.image experiments/2026-12-27-candidate-91/tp1.json)}" /b/sweep.py /mma/served-tp1.json /mma/served-tp4.json > "$out/sweep.log" 2>&1

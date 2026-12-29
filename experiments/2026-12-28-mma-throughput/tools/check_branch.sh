#!/usr/bin/env bash
# check_branch.py in the image, with this checkout's package: check_branch.sh OUTDIR
set -euo pipefail
out=$(realpath -m "$1"); mkdir -p "$out"; cd "$(git rev-parse --show-toplevel)"
kernels=$HOME/mma-throughput/old-kernels  # the changed kernels' sources without the directive, from runs/changed-kernel-sources.tar.gz
docker run --rm --name mma-check-$(basename "$out") --gpus all --ipc host --network none --memory 100g -w /b \
    -v "${PACKAGE:-$PWD/packages/spark_ds41/spark_ds41}:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/experiments/2026-12-28-mma-throughput/tools:/b:ro" \
    -v "$HOME/mma-throughput:/mma:ro" -v "$kernels:/kernels:ro" -v "$out:/out" -e JOBS -e ONLY -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint python3 "${IMAGE:-$(jq -r .set.container.image experiments/2026-12-27-candidate-91/tp1.json)}" /b/check_branch.py /mma/check.json /kernels $(cd ~/mma-throughput && ls served-*.json | sed "s|^|/mma/|") 2>&1 | grep -v "TileLang\|^\[" | tee "$out/check-branch.txt"

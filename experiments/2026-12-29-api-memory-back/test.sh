#!/usr/bin/env bash
# test.sh OUT.txt: vLLM's own tests of the server's middleware with patches 0061 and 0062, in an image from before them, run as a release runs them.
# About a minute, two cores, 6 GiB, no engine and no kernels. Touches nothing but its own container, which goes when it ends.
set -uo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
image=${IMAGE:-spark-ds41f:exp-candidate-91-r12} c91=$PWD/experiments/2026-12-27-candidate-91
timeout --kill-after=30 600 docker run --rm --init --pull=never --network=none --gpus all --cpuset-cpus="${CPUS:-0-1}" --memory=6g --memory-swap=6g \
    -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/scripts/release_tests:/b:ro" \
    -v "$c91/vllm-shared-vocabulary:/p1:ro" -v "$c91/vllm-api-memory:/p2:ro" \
    -w /opt/spark-ds41f/candidate/vllm -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm --entrypoint bash "$image" -c '
        cat /p1/0061-*.patch /p2/0062-*.patch | patch -s -p1 || exit 9
        python3 -m pytest -q -rfEs -p no:cacheprovider -p tblib_stub -p offline_skip tests/entrypoints/unit_tests/serve/middleware' 2>&1 | tee "$1"
exit "${PIPESTATUS[0]}"

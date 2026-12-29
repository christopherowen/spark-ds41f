#!/usr/bin/env bash
# test.sh OUT.txt: vLLM's tests/tokenizers_/test_hf.py with patch 0061, in an image from before that patch, run as a release runs it.
# About a minute, two cores, 6 GiB, no engine and no kernels. Touches nothing but its own container, which goes when it ends.
set -uo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
image=${IMAGE:-spark-ds41f:exp-candidate-91-r12} hub=$HOME/.cache/huggingface/hub model=models--deepseek-ai--DeepSeek-V4.1-Flash-1214
snapshot=$(basename "$(ls -d "$hub/$model"/snapshots/* | head -1)")
timeout --kill-after=30 600 docker run --rm --init --pull=never --network=none --gpus all --cpuset-cpus="${CPUS:-0-1}" --memory=6g --memory-swap=6g \
    -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/scripts/release_tests:/b:ro" \
    -v "$PWD/experiments/2026-12-27-candidate-91/vllm-shared-vocabulary:/p:ro" -v "$hub/$model:/hub/$model:ro" \
    -w /opt/spark-ds41f/candidate/vllm -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm \
    -e DS41F_SNAPSHOT="/hub/$model/snapshots/$snapshot" --entrypoint bash "$image" -c '
        patch -s -p1 < /p/0061-*.patch || exit 9
        python3 -c "import vllm.tokenizers.hf as m; print(m.__file__, hasattr(m, \"copy_sharing_model\"))"
        python3 -m pytest -q -rfEs -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models tests/tokenizers_/test_hf.py' 2>&1 | tee "$1"
exit "${PIPESTATUS[0]}"

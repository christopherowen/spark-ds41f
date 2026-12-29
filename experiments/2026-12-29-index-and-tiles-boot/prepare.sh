#!/usr/bin/env bash
# prepare.sh DIR   writes DIR/prompts.json for client.py; needs the r12 image and the served checkpoint's tokenizer, no GPU, a few seconds
set -euo pipefail
dir=$(realpath -m "$1"); cd "$(dirname "$0")"; here=$PWD; cd "$(git rev-parse --show-toplevel)"; mkdir -p "$dir/texts"
git archive 917ff6c7bd0 docs | tar -x -C "$dir/texts"
git show 46cc49111f1:experiments/2026-12-28-memory-for-experts/client.py > "$dir/lists.py"
cp "$(ls "$HOME"/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*/tokenizer.json | head -1)" "$dir/tokenizer.json"
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$here:/h:ro" -v "$dir:/d" --entrypoint python3 spark-ds41f:exp-candidate-91-r12 /h/prompts.py /d/tokenizer.json /d/texts/docs /d/prompts.json /d/lists.py
sha256sum "$dir/prompts.json"

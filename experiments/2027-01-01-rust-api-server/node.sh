#!/usr/bin/env bash
# node.sh RUST OUTDIR: everything that needs a Spark but no engine, on a node that this run holds: the memory of both servers (measure.sh), of the Python process that stays beside the Rust server (parent.py),
# and the token ids both servers make of the same chats (prompts.py). About six minutes, five cores. Touches only its own containers, which go when they end.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); cd "$(git -C "$here" rev-parse --show-toplevel)" || exit 1
export RUST=$1; out=$2; mkdir -p "$out"; image=${IMAGE:-spark-ds41f:exp-candidate-92-r7} hub=$HOME/.cache/huggingface/hub model=models--deepseek-ai--DeepSeek-V4.1-Flash-1214 name=rust-api-node-$$
trap 'docker rm -fv "$name" > /dev/null 2>&1' EXIT
# Both at the same time, each on five fast cores of its own.
"$here/measure.sh" "$out/memory-python.txt" python > /dev/null & CPUS=15-19 SERVER_CPUS=18,19 CLIENT_CPUS=15-17 "$here/measure.sh" "$out/memory-rust.txt" rust > /dev/null & wait
cat "$out"/memory-python.txt "$out"/memory-rust.txt
inside() { docker run --rm -i --init --pull=never --network=none --gpus all --cpuset-cpus=5-9 --memory=16g --memory-swap=16g --name "$name" -v "$RUST:/vllm-rs:ro" -v "$here:/m:ro" -v "$PWD:/repo:ro" -v "$hub/$model:/hub/$model:ro" \
    -e VLLM_RUST_FRONTEND_PATH=/vllm-rs -e MALLOC_ARENA_MAX=2 -e MALLOC_MMAP_THRESHOLD_=1048576 -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e PYTHONDONTWRITEBYTECODE=1 -w /opt/spark-ds41f/candidate/vllm --entrypoint bash "$image" -c "$1"; }
for kind in python rust; do inside "python3 -c 'import json, os; o = json.load(open(\"/m/options.json\")); os.execvp(\"python3\", [\"python3\", \"/m/parent.py\", \"$kind\", *o])' 2> /tmp/err; echo \"rc \$?\"; tail -n 5 /tmp/err" 2>&1 | grep -vE "^\(|INFO" | tee "$out/parent-$kind.txt"; done
s=/hub/$model/snapshots/$(basename "$(ls -d "$hub/$model"/snapshots/* | head -1)")
inside "o='$s --served-model-name m --host 127.0.0.1 --tokenizer-mode deepseek_v41 --max-model-len 1048576 --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41'
    python3 -m vllm.entrypoints.cli.main launch render \$o --port 8100 > /tmp/a 2>&1 & /vllm-rs render \$o --port 8101 > /tmp/b 2>&1 &
    for p in 8100 8101; do for i in \$(seq 60); do python3 -c \"import urllib.request as u; u.urlopen('http://127.0.0.1:\$p/health', timeout=2)\" 2> /dev/null && break; sleep 2; done; done
    python3 /m/prompts.py http://127.0.0.1:8100 http://127.0.0.1:8101 m /repo/docs/love /repo/experiments/2026-09-25-vision/fixtures; echo \"rc \$?\"; grep -iE 'error|traceback|panic' /tmp/a /tmp/b | head -5" 2>&1 | tee "$out/prompts.txt"
echo "done"

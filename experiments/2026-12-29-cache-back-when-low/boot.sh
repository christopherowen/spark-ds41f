#!/usr/bin/env bash
# One boot on one Spark, about 25 minutes: boot.sh HOLDER [SLOTS PROMPT_SLOTS], from a checkout of the commit to test at ~/one-spark-gains/repo; HOLDER is a part of the hold's name.
# The server counts the tokens of a million-token text first, then the requests of ../2026-12-29-round-four-boot, with 25 short prompts more. Results: ~/cache-back/out/cache-back-1.
set -uo pipefail
here=experiments/2026-12-29-cache-back-when-low four=experiments/2026-12-29-round-four-boot gains=experiments/2026-12-28-one-spark-gains
export HOLDER=$1 CLIENT=$four/client.py OUT=~/cache-back/out KV_BYTES=1148313600 COUNT_FIRST=1 STOP_GIB=2.1
slots=${2:-5869} prompt_slots=${3:-563}
SET=$(git rev-parse HEAD); export SET BASE=$SET
mkdir -p "$OUT"; dir=$OUT/cache-back-1
[[ $(jq -r .holder ~/spark-hold.json) == *"$HOLDER"* && -z $(docker ps -q) ]] || { echo "the hold does not name $HOLDER, or a container runs"; exit 1; }
hub=~/.cache/huggingface/hub; tokenizer=$(ls $hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*/tokenizer.json | head -1)
FULL_CHARS=$(docker run --rm --network none -v "$hub:/hub:ro" -v "$PWD:/repo:ro" --entrypoint python3 spark-ds41f:exp-candidate-91-r12 /repo/$four/full_chars.py "/hub${tokenizer#"$hub"}" /repo 2> "$OUT/full-chars.txt")
export FULL_CHARS; echo "characters of the full context: ${FULL_CHARS:-unknown}"
$gains/node.sh boot cache-back-1 "$SET" "$slots" "$prompt_slots" all
{
    python3 $four/compare.py "$dir/client.json"
    grep -hE "^start exit|lowest" "$dir/summary.txt"
    echo "returns of PyTorch's cache: $(grep -c "PyTorch's cache gave" "$dir/engine.log")"; grep -h "PyTorch's cache gave" "$dir/engine.log" | sed 's/.*INFO //' | cut -c1-260
    echo "slots without memory: $(grep -c 'stay without memory' "$dir/engine.log") times"; grep -h 'stay without memory' "$dir/engine.log" | cut -c1-330
    grep -hoE "GPU KV cache size: [0-9,]+ tokens|total_slots=[0-9]+" "$dir/engine.log" | sort -u
    echo "errors: $(grep -cE ' ERROR |Traceback' "$dir/engine.log"), of the drive: $(grep -c 'io_uring_submit failed' "$dir/engine.log")"
    python3 experiments/2026-12-29-proven-for-candidate-91/speeds.py experiments/2026-12-29-window-blocks-and-freed-memory/results/boot-{1,2}/client.json $four/results/round-four-1/client.json "$dir/client.json"
} 2>&1 | tee "$OUT/compare.txt"
echo BOOT DONE

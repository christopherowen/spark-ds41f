#!/usr/bin/env bash
# One boot on one Spark, about 22 minutes: boot.sh HOLDER, from a checkout of the commit to test at ~/one-spark-gains/repo; HOLDER is a part of the hold's name.
# 5,869 slots, 563 of them for prompts, KV memory for the shared window blocks. Results: ~/round-four/out/round-four-1.
set -uo pipefail
here=experiments/2026-12-29-round-four-boot gains=experiments/2026-12-28-one-spark-gains
export HOLDER=$1 CLIENT=$here/client.py OUT=~/round-four/out KV_BYTES=1148313600
SET=$(git rev-parse HEAD); export SET BASE=$SET
mkdir -p "$OUT"; dir=$OUT/round-four-1
$gains/node.sh boot round-four-1 "$SET" 5869 563 all
{
    python3 $here/compare.py "$dir/client.json"
    grep -hE "^start exit|lowest" "$dir/summary.txt"
    echo "lent slots refused their memory: $(grep -c 'stay without memory' "$dir/engine.log") times"; grep -h 'stay without memory' "$dir/engine.log" | cut -c1-330
    grep -hoE "GPU KV cache size: [0-9,]+ tokens|total_slots=[0-9]+" "$dir/engine.log" | sort -u
    echo "errors: $(grep -cE ' ERROR |Traceback' "$dir/engine.log"), of the drive: $(grep -c 'io_uring_submit failed' "$dir/engine.log")"
    python3 experiments/2026-12-29-proven-for-candidate-91/speeds.py $gains/results/stack/base-{2,3}/client.json experiments/2026-12-29-window-blocks-and-freed-memory/results/boot-{1,2}/client.json "$dir/client.json"
} 2>&1 | tee "$OUT/compare.txt"
echo BOOT DONE

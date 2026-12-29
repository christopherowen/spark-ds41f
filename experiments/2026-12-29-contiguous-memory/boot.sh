#!/usr/bin/env bash
# One boot on one Spark of candidate-91 r16 with the freed memory, plus the slots allocated before the small free pieces: about 11 minutes.
#   boot.sh HOLDER     from ~/one-spark-gains/repo on the node, at this branch; HOLDER is a part of the hold's name. Results: ~/contiguous-memory/boot
# Its counterpart is freed-1 of experiments/2026-12-29-memory-of-many-lengths: the same package without this change, the same slots and prompts.
set -uo pipefail
export HOLDER=$1 CLIENT=experiments/2026-12-29-memory-of-many-lengths/client.py OUT=~/contiguous-memory/boot LIMIT_S=${LIMIT_S:-300}
export BASE=48d4f7a482954181d1f6127d902072316d57cd2a SET=43155a80aa5130465eeb304278a2ba745781f167
gains=experiments/2026-12-28-one-spark-gains here=experiments/2026-12-29-contiguous-memory
mkdir -p "$OUT/blocks"
note() { echo "$(date -u +%T) $1: $(grep -E 'MemAvailable|SecPageTables' /proc/meminfo | tr -s ' ' | xargs), free blocks of each size: $(awk '/Normal/{$1=$2=$3=$4=""; print}' /proc/buddyinfo | xargs)" | tee -a "$OUT/node-state.txt"; }
note "before slots-first-1"
# The free blocks four times a second. It ends by itself after 20 minutes, or below.
sudo -n python3 $here/free_blocks_logger.py "$OUT/blocks" "$USER" 0.33 0.25 > "$OUT/blocks/logger.out" 2>&1 &
$gains/node.sh boot slots-first-1 "$SET" 5781 563 freed; code=$?
kill "$(cat "$OUT/blocks/pid")"
note "after slots-first-1"
grep -hE "sponge|small free pieces|contiguous CUDA pool|stay without memory" "$OUT/slots-first-1/engine.log" | cut -c1-330 | tee "$OUT/lines.txt"
python3 $here/slots_got.py "$OUT/slots-first-1/engine.log" "$OUT/blocks/free-blocks.jsonl" | tee "$OUT/slots-got.txt"
grep "lowest MemAvailable" "$OUT/slots-first-1/summary.txt"
python3 $gains/same.py $gains/results/stack/set-0/client.json "$OUT/slots-first-1/freed.json" 2>&1 | tail -3
echo "BOOT DONE, exit $code"; exit $code

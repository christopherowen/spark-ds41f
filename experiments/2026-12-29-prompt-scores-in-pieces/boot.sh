#!/usr/bin/env bash
# One boot on one Spark, about 10 minutes: boot.sh HOLDER, from a checkout of the commit to test; HOLDER is a part of the hold's name.
# 5,781 slots, 563 of them for prompts. Results: ~/prompt-scores/out/pieces-1, compared with the client.json of `freed-1` (BEFORE=PATH for another one).
set -uo pipefail
export HOLDER=$1 CLIENT=experiments/2026-12-29-prompt-scores-in-pieces/client.py OUT=~/prompt-scores/out
SET=$(git rev-parse HEAD); export SET BASE=$SET
here=experiments/2026-12-29-prompt-scores-in-pieces gains=experiments/2026-12-28-one-spark-gains
mkdir -p "$OUT"
LIMIT_S=${LIMIT_S:-450} $gains/node.sh boot pieces-1 "$SET" 5781 563 all
python3 $here/compare.py "${BEFORE:-$here/results/freed-1.json}" "$OUT/pieces-1/client.json" | tee "$OUT/compare.txt"
echo BOOT DONE

#!/usr/bin/env bash
# Two boots on one Spark, about 24 minutes. visit.sh HOLDER, from a checkout of the commit to test; HOLDER is a part of the hold's name. Results: ~/many-lengths/out
#   freed-1  candidate-91 r16 with the freed memory, 5,781 slots: its lowest free memory and its answers against the recorded ones, then prompts of many lengths
#   block-1  the same with one block for the memory of prompt steps: the same prompts of many lengths
# Before and after each boot it notes SecPageTables and the free blocks of Linux's largest size. No second boot is started after LAST (HH:MM UTC).
set -uo pipefail
export HOLDER=$1 CLIENT=experiments/2026-12-29-memory-of-many-lengths/client.py OUT=~/many-lengths/out
export BASE=48d4f7a482954181d1f6127d902072316d57cd2a; SET=$(git rev-parse HEAD); export SET
LAST=${LAST:-02:32} gains=experiments/2026-12-28-one-spark-gains
mkdir -p "$OUT"
note() { echo "$(date -u +%T) $1: $(grep -E 'MemAvailable|SecPageTables' /proc/meminfo | tr -s ' ' | xargs), free blocks of each size: $(awk '/Normal/{$1=$2=$3=$4=""; print}' /proc/buddyinfo | xargs)" | tee -a "$OUT/node-state.txt"; }
# Tests that compare the whole node's free memory or take the display's memory need a node of their own: for the two branches of the freed memory.
tests() { local name=$1 commit=$2 base=$3; shift 3; $gains/tests.sh "$OUT/tests-$name" "$commit" "$base" "$@" 2>&1 | tail -3 | sed "s/^/$name: /" | tee -a "$OUT/tests.txt"; }
until [[ $(jq -r .holder ~/spark-hold.json) == *"$HOLDER"* && -z $(docker ps -q) ]]; do sleep 2; done
note "at the start"
export IMAGE=spark-ds41f:exp-candidate-91-r12 JOBS=1
tests candidate "$BASE" 3e4970b73d0 tests/test_prompt_memory.py tests/v1/worker/test_display_carveout.py tests/kernels/moe/test_expert_pool_moves.py
tests stack 0b06550ce1b 307279b9079 tests/test_prompt_memory.py tests/v1/worker/test_display_carveout.py
note "before freed-1"
LIMIT_S=640 $gains/node.sh boot freed-1 "$BASE" 5781 563 freed
for before in base-0 set-0 set-edge; do echo "freed-1 against the recorded $before: $(python3 $gains/same.py $gains/results/stack/$before/client.json "$OUT/freed-1/freed.json" 2>&1 | tail -3 | tr '\n' ' ')" | tee -a "$OUT/same.txt"; done
note "after freed-1"
[[ $(date -u +%H:%M) < $LAST ]] && LIMIT_S=400 $gains/node.sh boot block-1 "$SET" 5781 563 lengths
note "after block-1"
echo VISIT DONE

#!/bin/bash
# chain.sh AFTER TAG[:MODE] ...: when out/AFTER-marks.txt has ended, boot and run each arm in turn. TAG is SHAPE-ARM-BOOT.
# A failed boot or an engine that is gone stops the chain. stop-chain ends it after the current boot.
cd ~/spark-lab/agents/temp0-repeatability || exit 1
until grep -q ' end$' out/$1-marks.txt; do sleep 3; done; shift
for item in "$@"; do
  [ -e stop-chain ] && { echo "$(date -u +%T) told to stop"; exit; }
  tag=${item%%:*}; mode=${item#$tag}; arm=${tag%-*}
  echo "$(date -u +%T) boot $tag"
  bash boot.sh $arm > logs/boot-$tag.log 2>&1 || { echo "$(date -u +%T) boot failed: $tag"; exit 1; }
  timeout 1800 ./run.sh $tag ${mode#:} || { echo "$(date -u +%T) run failed: $tag"; exit 1; }
done
echo "$(date -u +%T) chain done"

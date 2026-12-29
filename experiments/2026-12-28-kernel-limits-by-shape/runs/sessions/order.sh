#!/usr/bin/env bash
# after the attention tests: what the tile starts touch, then launch order, then the drafter's head; ends by 20:29 UTC
R=$HOME/kernel-limits/results/s3; T=experiments/2026-12-28-kernel-limits-by-shape/tools
for p in $(pgrep -f "^bash /home/admin/kernel-limits/extra.sh$"); do kill $p; done
while ! grep -q " attention: " $R/session.log; do sleep 0.5; done
for p in $(pgrep -f "^bash /home/admin/kernel-limits/(rest2|rest2-steps).sh$"); do kill $p; done
docker stop -t 2 kernel-limits > /dev/null 2>&1; sleep 1
cd ~/kernel-limits/src; git pull -q --ff-only
echo "$(date -u +%T) at $(git log --format=%h -1); order.sh takes over, the vocab start before this line did not run" >> $R/session.log
check() { local n=$1 left; shift; left=$(( $(date -u -d 20:29 +%s) - $(date -u +%s) )); (( left > 40 )) || { echo "$(date -u +%T) no time for $n" >> $R/session.log; return; }
  echo "$(date -u +%T) start $n" >> $R/session.log; ( sleep $left; docker stop -t 2 kernel-limits ) > /dev/null 2>&1 & local w=$!
  bash $T/run.sh $R/test-$n.txt test "$@" > /dev/null 2>&1; pkill -P $w; kill $w 2>/dev/null
  echo "$(date -u +%T) $n: $(tail -1 $R/test-$n.txt)" >> $R/session.log; }
K=tests/kernels
check starts $K/moe/test_deepseek_v41_tilelang_moe.py -k "tile_height or slot"
check slots $K/moe/test_deepseek_v41_expert_slots.py $K/moe/test_expert_pool_prefill_plan.py $K/moe/test_tilelang_moe_column_strips.py
check pdl $K/test_deepseek_v41_tilelang_pdl.py
check head $K/quantization/test_deepseek_v41_tilelang_vocab.py -k "drafter"
echo "$(date -u +%T) all done" >> $R/session.log

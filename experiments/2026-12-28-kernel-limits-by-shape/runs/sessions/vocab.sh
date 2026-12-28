#!/usr/bin/env bash
# after steps.sh: the vocab and split-step tests; nothing starts after 20:20 UTC
R=$HOME/kernel-limits/results/s3; T=experiments/2026-12-28-kernel-limits-by-shape/tools
while pgrep -f "^bash /home/admin/kernel-limits/steps.sh$" > /dev/null; do sleep 2; done
cd ~/kernel-limits/src
[[ $(date -u +%H%M) < 2020 ]] || { echo "$(date -u +%T) no time for the vocab tests" >> $R/session.log; exit; }
echo "$(date -u +%T) start vocab tests" >> $R/session.log
bash $T/run.sh $R/test-vocab.txt test tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py -k "drafter or head" > /dev/null 2>&1
echo "$(date -u +%T) vocab: $(tail -1 $R/test-vocab.txt)" >> $R/session.log

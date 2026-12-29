#!/usr/bin/env bash
R=$HOME/kernel-limits/results/s3; T=experiments/2026-12-28-kernel-limits-by-shape/tools
while pgrep -f "^bash /home/admin/kernel-limits/rest2-steps.sh$" > /dev/null; do sleep 1; done
cd ~/kernel-limits/src
[[ $(date -u +%H%M) < 2024 ]] || { echo "$(date -u +%T) no time for pdl" >> $R/session.log; exit; }
echo "$(date -u +%T) start pdl" >> $R/session.log
timeout 280 bash $T/run.sh $R/test-pdl.txt test tests/kernels/test_deepseek_v41_tilelang_pdl.py > /dev/null 2>&1
echo "$(date -u +%T) pdl: $(tail -1 $R/test-pdl.txt)" >> $R/session.log

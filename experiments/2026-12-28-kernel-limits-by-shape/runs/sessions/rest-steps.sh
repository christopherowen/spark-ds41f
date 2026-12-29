#!/usr/bin/env bash
# each driver with a limit in seconds, one after another; nothing starts after 20:15 UTC
cd ~/kernel-limits/src; R=$HOME/kernel-limits/results/s3; T=experiments/2026-12-28-kernel-limits-by-shape/tools
go() { local name=$1 most=$2; shift 2; [[ $(date -u +%H%M) < 2015 ]] || { echo "$(date -u +%T) no time for $name" >> $R/session.log; return; }
  echo "$(date -u +%T) start $name" >> $R/session.log; ( sleep $most; docker stop -t 2 kernel-limits ) > /dev/null 2>&1 & local w=$!
  bash $T/run.sh $R/$name.jsonl "$@" > /dev/null 2>&1; local code=$?; pkill -P $w; kill $w 2>/dev/null; sleep 3
  echo "$(date -u +%T) $name exit $code $(grep -c DIFFERENT $R/$name.txt) different" >> $R/session.log; }
export MODEL_DIR=$(ls -d ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/* | head -1)
go tile-starts-4 110 expert_tiers.py 4 205 412 512 640 768
unset MODEL_DIR
go head-tall-b 60 head_rows.py 130
go plan-1m-b 150 scorer_rows.py plan 1048576 candidates
check() { local n=$1; shift; [[ $(date -u +%H%M) < 2020 ]] || { echo "$(date -u +%T) no time for $n" >> $R/session.log; return; }
  echo "$(date -u +%T) start $n" >> $R/session.log
  bash $T/run.sh $R/test-$n.txt test "$@" > /dev/null 2>&1; echo "$(date -u +%T) $n: $(tail -1 $R/test-$n.txt)" >> $R/session.log; }
check moe tests/kernels/moe/test_deepseek_v41_tilelang_moe.py
check attention tests/kernels/attention/test_deepseek_v41_tilelang.py tests/kernels/attention/test_deepseek_v41_candidate_blocks.py
check vocab tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py -k "drafter or head"
check slots tests/kernels/moe/test_deepseek_v41_expert_slots.py tests/kernels/moe/test_tilelang_moe_column_strips.py
check mhc tests/kernels/test_deepseek_v41_tilelang_mhc.py -k "finalize"
echo "$(date -u +%T) all done" >> $R/session.log

#!/usr/bin/env bash
# each driver with a limit in seconds, one after another; nothing starts after 20:15 UTC
cd ~/kernel-limits/src; R=$HOME/kernel-limits/results/s3; T=experiments/2026-12-28-kernel-limits-by-shape/tools
go() { local name=$1 most=$2; shift 2; [[ $(date -u +%H%M) < 2015 ]] || { echo "$(date -u +%T) no time for $name" >> $R/session.log; return; }
  echo "$(date -u +%T) start $name" >> $R/session.log; ( sleep $most; docker stop -t 2 kernel-limits ) > /dev/null 2>&1 & local w=$!
  bash $T/run.sh $R/$name.jsonl "$@" > /dev/null 2>&1; local code=$?; pkill -P $w; kill $w 2>/dev/null; sleep 3
  echo "$(date -u +%T) $name exit $code $(grep -c DIFFERENT $R/$name.txt) different" >> $R/session.log; }
export MODEL_DIR=$(ls -d ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/* | head -1)
go tile-starts-1 170 expert_tiers.py 1 128 192 256 320 384 512 768 1023 1024 1280 1535
go tile-starts-2 170 expert_tiers.py 2 128 192 256 320 384 512 768 1023 1024 1280 1535
unset MODEL_DIR
go head-tall-b 60 head_rows.py 130
go plan-1m-b 150 scorer_rows.py plan 1048576 candidates
for t in moe/test_deepseek_v41_tilelang_moe quantization/test_deepseek_v41_tilelang_vocab attention/test_deepseek_v41_tilelang attention/test_deepseek_v41_candidate_blocks test_deepseek_v41_tilelang_mhc moe/test_deepseek_v41_expert_slots; do
  [[ $(date -u +%H%M) < 2020 ]] || { echo "$(date -u +%T) no time for $t" >> $R/session.log; continue; }
  echo "$(date -u +%T) start $t" >> $R/session.log; n=$(basename $t)
  bash $T/run.sh $R/test-$n.txt test tests/kernels/$t.py > /dev/null 2>&1; echo "$(date -u +%T) $n: $(tail -1 $R/test-$n.txt)" >> $R/session.log
done
echo "$(date -u +%T) all done" >> $R/session.log

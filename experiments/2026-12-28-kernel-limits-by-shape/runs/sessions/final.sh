#!/usr/bin/env bash
# the last timings and tests on this node; nothing starts after 20:15 UTC, everything stops at 20:29
R=$HOME/kernel-limits/results/s3
for p in $(pgrep -f "^bash /home/admin/kernel-limits/(then|more).sh$"); do kill $p; done
while docker ps --format '{{.Names}}' | grep -q '^kernel-limits$'; do sleep 1; done
echo "$(date -u +%T) attention-16 ended" >> $R/session.log
cd ~/kernel-limits/src; git pull -q --ff-only; echo "$(date -u +%T) at $(git log --format=%h -1)" >> $R/session.log
sed "/^go /d; /^export MODEL_DIR/d; /^echo .*done/d; /^A=/d" ~/kernel-limits/last.sh > ~/kernel-limits/steps.sh
cat >> ~/kernel-limits/steps.sh <<"X"
export MODEL_DIR=$(ls -d ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/* | head -1)
go tile-starts-1 170 expert_tiers.py 1 128 192 256 320 384 512 768 1023 1024 1280 1535
go tile-starts-2 170 expert_tiers.py 2 128 192 256 320 384 512 768 1023 1024 1280 1535
unset MODEL_DIR
go head-tall 100 head_rows.py 130
go plan-1m-b 150 scorer_rows.py plan 1048576 candidates
for t in moe/test_deepseek_v41_tilelang_moe attention/test_deepseek_v41_tilelang attention/test_deepseek_v41_candidate_blocks test_deepseek_v41_tilelang_mhc moe/test_deepseek_v41_expert_slots; do
  [[ $(date -u +%H%M) < 2020 ]] || { echo "$(date -u +%T) no time for $t" >> $R/session.log; continue; }
  echo "$(date -u +%T) start $t" >> $R/session.log; n=$(basename $t)
  bash $T/run.sh $R/test-$n.txt test tests/kernels/$t.py > /dev/null 2>&1; echo "$(date -u +%T) $n: $(tail -1 $R/test-$n.txt)" >> $R/session.log
done
echo "$(date -u +%T) all done" >> $R/session.log
X
bash ~/kernel-limits/steps.sh

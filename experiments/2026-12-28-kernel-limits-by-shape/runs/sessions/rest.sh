#!/usr/bin/env bash
# the rest in a better order; takes over from steps.sh once tile-starts-2 has ended
R=$HOME/kernel-limits/results/s3
while ! grep -q "tile-starts-2 exit" $R/session.log; do sleep 1; done
for p in $(pgrep -f "^bash /home/admin/kernel-limits/(final|steps|vocab).sh$"); do kill $p 2>/dev/null; done
docker stop -t 2 kernel-limits > /dev/null 2>&1; sleep 2
echo "$(date -u +%T) rest.sh takes over; a head-tall start before this line did not run" >> $R/session.log
sed "/^go /d; /^export MODEL_DIR/d; /^echo .*done/d; /^A=/d" ~/kernel-limits/last.sh > ~/kernel-limits/rest-steps.sh
cat >> ~/kernel-limits/rest-steps.sh <<"X"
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
X
bash ~/kernel-limits/rest-steps.sh

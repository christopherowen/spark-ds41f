#!/usr/bin/env bash
# today.sh COMMIT BASE UNTIL [JOB...]   the missing timings, on a node of our own: compile all cases four at a time, then time them one after the other.
# COMMIT: the tools. BASE: today's kernels without the directive. UNTIL: HHMM (UTC); no job starts after it. Everything lives in ~/kernel-timings/mma.
set -uo pipefail
commit=$1 base=$2 until=$3; shift 3; top=$HOME/kernel-timings/mma
export IMAGE=spark-ds41f:exp-candidate-91-r12 PACKAGE=$top/mma-throughput/base/packages/spark_ds41/spark_ds41 MMA_KNOWN=check.json
cd "$top/tree"; old=experiments/2026-12-28-mma-throughput/tools new=/w/experiments/2026-12-29-mma-throughput-for-candidate-91/tools/test_todays_kernels.py
sed "s#\$HOME/mma-throughput#$top/mma-throughput#g" $old/tests.sh > "$top/tests.sh"
declare -A files=(
    [attention]="$new::test_attention" [halves]="$new::test_head_in_two_halves" [drafter]="$new::test_drafter_head" [vocab]="/w/$old/test_vocab_widths.py"
    [thresholds]="$new::test_row_thresholds" [router]="/w/$old/test_head_widths.py::test_router_partials"
    [indexer]="tests/kernels/attention/test_deepseek_v41_tilelang.py::test_candidate_chain_matches_the_release_positions")
out=$top/mma-throughput/out; mkdir -p "$out"
jobs=("$@"); ((${#jobs[@]})) || jobs=(attention vocab drafter halves indexer router)
if [[ ${COMPILE:-1} == 1 ]]; then
    list=(); for heads in 16 24 32; do list+=("$new::test_attention[$heads-128-0-256]" "$new::test_attention[$heads-192-0-256]" "$new::test_attention[$heads-128-512-128]" "$new::test_attention[$heads-128-512-256]"); done
    for j in "${jobs[@]}"; do [[ $j != attention ]] && list+=("${files[$j]}"); done
    [[ " ${jobs[*]} " == *" attention "* ]] || list=("${list[@]:12}")
    echo "$(date -u +%T) compile and compare"; JOBS=6 MMA_SHAPES=99 MMA_COMPARE=2 bash "$top/tests.sh" "$out/compare" compare "${list[@]}"
fi
for run in ${RUNS:-1 2}; do for j in "${jobs[@]}"; do
    ((10#$(date -u +%H%M) >= 10#$until)) && { echo "$(date -u +%T) time is up before $j $run"; exit 4; }
    echo "$(date -u +%T) $j $run"; MMA_SHAPES=99 MMA_COMPARE=1 bash "$top/tests.sh" "$out/$j-$run" time "${files[$j]}"
done; done
echo "$(date -u +%T) finished"

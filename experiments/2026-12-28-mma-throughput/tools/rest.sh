#!/usr/bin/env bash
# The second timing, job after job: rest.sh OUTDIR JOB...   (on the node, with its hold). Stops before a job when the hold is not
# mine, when someone asks for the node, or after MINUTES. AGREED: a requester whose turn is already settled in the order all sessions agreed on.
# A job's name can end in -N for another run. Jobs: branch null sweep fine-N (the configurations of ~/mma-throughput/candidates.txt) vocab head attention indexer experts tests eager
set -uo pipefail
root=$(realpath -m "$1"); shift; cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-mma-throughput; mkdir -p "$root"
experts=(4-6-counts0 1-6-counts0 4-3-counts0 1-3-counts0 2-6-counts0 3-6-counts0)  # Sparks, experts a token (3: the drafter)
attention=tests/kernels/attention/test_deepseek_v41_tilelang.py
export PACKAGE=$HOME/mma-throughput/base/packages/spark_ds41/spark_ds41
for job in "$@"; do
    if ! jq -r .holder ~/spark-hold.json 2>/dev/null | grep -q "mma-throughput"; then echo "$(date -u +%T) the hold is not mine, stopped before $job"; exit 3; fi
    asked=$(jq -r .requester ~/spark-request.json 2>/dev/null)
    if [[ -n $asked && $asked != mma-throughput* && $asked != "${AGREED:-none}"* ]]; then echo "$(date -u +%T) $asked asks for the node, stopped before $job"; exit 3; fi
    if (( SECONDS > ${MINUTES:-600} * 60 )); then echo "$(date -u +%T) time is up, stopped before $job"; exit 4; fi
    touch ~/mma-throughput/working; echo "$(date -u +%T) $job"
    case $job in
        branch*) PACKAGE= bash $here/tools/check_branch.sh "$root/$job" > /dev/null & bash $here/tools/check_branch.sh "$root/$job-base" > /dev/null; wait ;;  # base: a control
        null) MMA_NULL=1 bash $here/tools/sweep.sh "$root/null" ;;
        sweep*) bash $here/tools/sweep.sh "$root/$job" ;;
        fine-*) SWEEP_ONLY=$(cat ~/mma-throughput/candidates.txt) bash $here/tools/sweep.sh "$root/$job" ;;
        vocab*) MMA_SHAPES=99 MMA_COMPARE=${MMA_COMPARE:-2} bash $here/tools/tests.sh "$root/$job" time /w/$here/tools/test_vocab_widths.py ;;
        head*) MMA_SHAPES=99 MMA_COMPARE=${MMA_COMPARE:-2} bash $here/tools/tests.sh "$root/$job" time /w/$here/tools/test_head_widths.py ;;
        attention*) MMA_SHAPES=99 MMA_COMPARE=${MMA_COMPARE:-2} bash $here/tools/tests.sh "$root/$job" time /w/$here/tools/test_attention_widths.py ;;
        indexer*) MMA_COMPARE=${MMA_COMPARE:-2} bash $here/tools/tests.sh "$root/$job" time $attention::test_candidate_chain_matches_the_release_positions \
                     $attention::test_indexer_publishes_candidates $attention::test_indexer_scores_ignore_rows_past_the_extent
                 MMA_FIT=3 MMA_COMPARE=${MMA_COMPARE:-2} bash $here/tools/tests.sh "$root/$job-three-blocks" time $attention::test_candidate_chain_matches_the_release_positions ;;
        warm*)  # fills the compile cache four at a time and compares outputs; the compile check beside it. Nothing is timed.
            mapfile -t cases < <(for c in "${experts[@]}"; do echo "/w/$here/tools/test_expert_shapes.py::test_experts[$c]"; done)
            PACKAGE= bash $here/tools/check_branch.sh "$root/branch" > /dev/null &
            MMA_SHAPES=99 MMA_COMPARE=${MMA_COMPARE:-2} bash $here/tools/tests.sh "$root/$job" compare "${cases[@]}" /w/$here/tools/test_attention_widths.py /w/$here/tools/test_vocab_widths.py /w/$here/tools/test_head_widths.py \
                $attention::test_candidate_chain_matches_the_release_positions $attention::test_indexer_publishes_candidates $attention::test_indexer_scores_ignore_rows_past_the_extent; wait ;;
        experts-*) MMA_SHAPES=99 MMA_COMPARE=${MMA_COMPARE:-2} bash $here/tools/tests.sh "$root/experts" time "/w/$here/tools/test_expert_shapes.py::test_experts[${job#experts-}]" ;;
        again-*) MMA_SHAPES=99 MMA_COMPARE=${MMA_COMPARE:-2} bash $here/tools/tests.sh "$root/experts-2" time "/w/$here/tools/test_expert_shapes.py::test_experts[${job#again-}]" ;;  # the second run
        long-*|longnull-*)  # the strips (or CALLS) alone, at long prompts with six times the pairs; longnull: against itself
            MMA_NULL=$([[ $job == longnull-* ]] && echo 1 || echo 0) MMA_CALLS="${CALLS:-strip_N=[0-9]}" ROWS="8192 16384 32768" MMA_PAIRS=48 MMA_SHAPES=99 MMA_COMPARE=1 \
                bash $here/tools/tests.sh "$root/${job%%-*}${RUN:+-$RUN}" time "/w/$here/tools/test_expert_shapes.py::test_experts[${job#*-}]" ;;
        tests*) bash $here/tools/branch_tests.sh "$root/$job" ;;
        eager) bash $here/tools/eager.sh "$root/eager" ;;
        *) echo "unknown job $job" ;;
    esac
    code=$?; echo "$(date -u +%T) $job exit $code"
done
echo finished

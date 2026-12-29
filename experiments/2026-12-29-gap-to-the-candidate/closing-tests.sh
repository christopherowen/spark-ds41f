#!/usr/bin/env bash
# HOLD=... closing-tests.sh BEST CANDIDATE   The unit tests of BEST that its joined changes touch (experts, prompt memory, mHC, the reader), in the image of CANDIDATE, on a node without an engine. About 10 minutes.
# As tests.sh of 2026-12-29-memory-round-two: the test that compares the node's free memory runs alone, the others side by side. Exit 0 only if every file passed. Results in $W/tests.
set -uo pipefail; source "$(dirname "$0")/common.sh"; best=${1:?BEST} commit=${2:?CANDIDATE} main=${MAIN:-$HOME/projects/spark-ds41f} out=$W/tests; hold_is_ours; nothing_runs
git -C $main fetch -q origin; image=$(git -C $main show "$commit:experiments/2026-12-27-candidate-91/tp1.json" | jq -r .set.container.image); docker image inspect "$image" > /dev/null 2>&1 || stop "$image is not on this node"
r=$W/tests-repo; [[ -d $r/.git ]] || git clone -q --shared --no-checkout $main $r || stop clone; git -C $r checkout -q --detach "$best" || stop checkout
cd $r || exit 1; mkdir -p "$out" cache/unit-work; rm -f "$out/failed"; proven=experiments/2026-12-29-proven-for-candidate-91
warm=$(du -s ~/*/cache/unit-work/tilelang ~/*/*/cache/unit-work/tilelang 2> /dev/null | sort -n | tail -1 | cut -f2); [[ -z $warm || -e cache/unit-work/tilelang ]] || cp -r "$warm" cache/unit-work/tilelang 2> /dev/null
run() { # NAME CPUS FILE...
    local name=$1 cpus=$2 code; shift 2; rm -rf "${out:?}/$name"
    IMAGE=$image CPUS=$cpus MEMORY=16g timeout --kill-after=30 900 bash $proven/unit.sh "$out/$name" "$best" "$@" > "$out/$name.txt" 2>&1; code=$?
    say "tests $name: exit $code, $(grep -E ' passed| failed' "$out/$name.txt" | tail -1)"; [[ $code == 0 ]] || touch "$out/failed"
}
mapfile -t experts < $proven/experts.txt; third=$(( (${#experts[@]} + 2) / 3 ))
run prompt-memory 0-19 tests/test_prompt_memory.py
run experts-1 0-4 "${experts[@]:0:third}" & run experts-2 5-9 "${experts[@]:third:third}" & run experts-3 10-14 "${experts[@]:2*third}" &
run others 15-19 tests/kernels/test_deepseek_v41_tilelang_mhc.py tests/test_native_reader_failures.py tests/kernels/test_prepare_memory_awareness.py tests/v1/worker/test_gpu_prompt_scores_in_pieces.py tests/test_cluster_features.py &
wait; [[ ! -e $out/failed ]] && say "TESTS of ${best:0:11}: all passed" || stop "TESTS of ${best:0:11}: not all passed, see $out"

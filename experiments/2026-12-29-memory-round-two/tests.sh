#!/usr/bin/env bash
# tests.sh DIRECTORY SECONDS   The unit tests of this checkout's commit that the change touches, on a node without an engine; ends by itself after SECONDS, with what is done by then.
#   first test_prompt_memory.py alone, which compares the node's free memory; then side by side the experts' list in three parts, and the compile processes with the prompt scores.
#   Ends with 0 only if every file passed. Containers: proven-unit-*, its own only.
set -uo pipefail
out=$(realpath -m "${1:?DIRECTORY}") until=$(( $(date +%s) + ${2:?SECONDS} )); cd "$(dirname "$0")/../.." || exit 1; mkdir -p "$out" cache/unit-work
proven=experiments/2026-12-29-proven-for-candidate-91 commit=$(git rev-parse HEAD) bad=$out/failed; rm -f "$bad"
say() { echo "$(date -u +%T) $*" | tee -a "$out/tests.txt"; }
[[ -z $(docker ps -q) ]] || { say "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
warm=$(du -s ~/*/cache/unit-work/tilelang ~/*/*/cache/unit-work/tilelang 2> /dev/null | sort -n | tail -1 | cut -f2)
[[ -z $warm || -e cache/unit-work/tilelang ]] || { cp -r "$warm" cache/unit-work/tilelang 2> /dev/null; say "kernel cache from $warm"; }
run() {  # run NAME CPUS FILE...
    local name=$1 cpus=$2; shift 2
    local left=$(( until - $(date +%s) )); (( left > 20 )) || { say "$name: no time"; touch "$bad"; return; }
    CPUS=$cpus MEMORY=16g timeout --kill-after=30 "$left" bash $proven/unit.sh "$out/$name" "$commit" "$@" > "$out/$name.txt" 2>&1; local code=$?
    say "$name: exit $code, $(grep -E ' passed| failed' "$out/$name.txt" | tail -1)"; [[ $code == 0 ]] || touch "$bad"
}
mapfile -t experts < $proven/experts.txt; third=$(( (${#experts[@]} + 2) / 3 ))
say "$(hostname), $commit"
run prompt-memory 0-19 tests/test_prompt_memory.py
run experts-1 0-4 "${experts[@]:0:third}" & run experts-2 5-9 "${experts[@]:third:third}" & run experts-3 10-14 "${experts[@]:2*third}" &
run compile-and-scores 15-19 tests/kernels/test_prepare_memory_awareness.py tests/v1/worker/test_gpu_prompt_scores_in_pieces.py tests/v1/worker/test_prepare_kernels.py tests/test_cluster_features.py &
wait
[[ ! -e $bad ]] && say "all passed" || { say "NOT ALL PASSED"; exit 1; }

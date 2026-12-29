#!/usr/bin/env bash
# tests.sh DIRECTORY SECONDS   The unit tests of this change on a node without an engine, the ones that decide first; ends by itself after SECONDS.
#   1. both changes: the small steps bit by bit and the reader   2. the shared expert alone (SHARED), the same files   3. both: the rest of the experts' list and
#   the changed kernels   4. the shared expert alone: the rest of the experts' list. Ends with 0 only if every file passed. Containers: proven-unit-*, its own only.
set -uo pipefail
SHARED=${SHARED-8b226fd98b3}  # empty: without the shared expert alone, as on a joined branch; then also test_prompt_memory.py, alone and first
out=$(realpath -m "${1:?DIRECTORY}") until=$(( $(date +%s) + ${2:?SECONDS} )); cd "$(dirname "$0")/../.." || exit 1; mkdir -p "$out" cache/unit-work
proven=experiments/2026-12-29-proven-for-candidate-91 both=$(git rev-parse HEAD) bad=$out/failed; rm -f "$bad"
say() { echo "$(date -u +%T) $*" | tee -a "$out/tests.txt"; }
[[ -z $(docker ps -q) ]] || { say "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
[[ -z $SHARED ]] || git cat-file -e "$SHARED" 2> /dev/null || git fetch -q origin exp/2026-12-29-shared-expert-before-routes || exit 1
warm=$(du -s ~/*/cache/unit-work/tilelang ~/*/*/cache/unit-work/tilelang 2> /dev/null | sort -n | tail -1 | cut -f2)
[[ -z $warm || -e cache/unit-work/tilelang ]] || { cp -r "$warm" cache/unit-work/tilelang 2> /dev/null; say "kernel cache from $warm"; }
run() {  # run NAME COMMIT CPUS FILE...
    local name=$1 commit=$2 cpus=$3; shift 3
    local left=$(( until - $(date +%s) )); (( left > 20 )) || { say "$name: no time"; touch "$bad"; return; }
    CPUS=$cpus MEMORY=16g timeout --kill-after=30 "$left" bash $proven/unit.sh "$out/$name" "$commit" "$@" > "$out/$name.txt" 2>&1; local code=$?
    say "$name: exit $code, $(grep -E ' passed| failed' "$out/$name.txt" | tail -1)"; [[ $code == 0 ]] || touch "$bad"
}
small=tests/kernels/moe/test_expert_pool_fast_decode.py reader=tests/test_native_reader_failures.py
mapfile -t experts < <(grep -vxF $small $proven/experts.txt); mapfile -t kernels < <(grep -vxFf $proven/experts.txt $proven/round-four.txt)
half=$(( (${#experts[@]} + 1) / 2 ))
say "$(hostname), both $both, the shared expert alone $SHARED"
[[ $SHARED ]] || run both-memory "$both" 0-19 tests/test_prompt_memory.py
run both-small "$both" 0-9 $small & run both-reader "$both" 10-14 $reader & wait
[[ -z $SHARED ]] || { run shared-small $SHARED 0-9 $small & run shared-reader $SHARED 10-14 $reader & wait; }
run both-experts-1 "$both" 0-4 "${experts[@]:0:half}" & run both-experts-2 "$both" 5-9 "${experts[@]:half}" & run both-kernels "$both" 10-19 "${kernels[@]}" & wait
[[ -z $SHARED ]] || { run shared-experts-1 $SHARED 0-9 "${experts[@]:0:half}" & run shared-experts-2 $SHARED 10-19 "${experts[@]:half}" & wait; }
[[ ! -e $bad ]] && say "all passed" || { say "NOT ALL PASSED"; exit 1; }

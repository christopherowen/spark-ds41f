#!/usr/bin/env bash
# tests.sh DIRECTORY   The unit tests of this checkout's commit before its boot, on a node without an engine: about 10 minutes with 20 cores.
#   side by side: the experts' list (two containers), the changed kernels with the prompt scores (two); then test_prompt_memory.py alone, because it compares the
#   node's free memory. Ends with 0 only if every file passed. Containers: proven-unit-*, its own only.
set -uo pipefail
out=$(realpath -m "${1:?DIRECTORY}"); cd "$(dirname "$0")/../.." || exit 1; mkdir -p "$out" cache/unit-work
proven=experiments/2026-12-29-proven-for-candidate-91 commit=$(git rev-parse HEAD) bad=$out/failed; rm -f "$bad"
say() { echo "$(date -u +%T) $*" | tee -a "$out/tests.txt"; }
[[ -z $(docker ps -q) ]] || { say "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
warm=$(du -s ~/*/cache/unit-work/tilelang ~/*/*/cache/unit-work/tilelang 2> /dev/null | sort -n | tail -1 | cut -f2)
[[ -z $warm || -e cache/unit-work/tilelang ]] || cp -r "$warm" cache/unit-work/tilelang 2> /dev/null
run() {  # run NAME CPUS FILE...
    local name=$1 cpus=$2; shift 2
    CPUS=$cpus MEMORY=16g timeout 1500 bash $proven/unit.sh "$out/$name" "$commit" "$@" > "$out/$name.txt" 2>&1; local code=$?
    say "$name: exit $code, $(grep -E ' passed| failed' "$out/$name.txt" | tail -1)"; [[ $code == 0 ]] || touch "$bad"
}
mapfile -t experts < $proven/experts.txt; mapfile -t kernels < $proven/round-four.txt
kernels=($(printf '%s\n' "${kernels[@]}" | grep -vxFf $proven/experts.txt)); half=$(( (${#experts[@]} + 1) / 2 ))
run experts-1 0-4 "${experts[@]:0:half}" & run experts-2 5-9 "${experts[@]:half}" &
run kernels-1 10-14 "${kernels[@]:0:1}" & run kernels-2 15-19 "${kernels[@]:1}" &
wait
run prompt-memory 0-19 tests/test_prompt_memory.py
[[ ! -e $bad ]] && say "all passed" || { say "NOT ALL PASSED"; exit 1; }

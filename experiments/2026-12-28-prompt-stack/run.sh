#!/usr/bin/env bash
# All arms in one mirrored order, so that each pair sees the same drift: run.sh OUTDIR [ARM...]
# An arm that has finished is skipped, so the script goes on where it stopped. Needs SONAR.
#   base    candidate-91 r10            tall   the 96-row prompt kernels, the base of the others
#   drive   tall + slots that the drive writes, with more read ahead     chunks  tall + two chunks a layer     both
#   all     both + shorter gaps between routes and kernels
set -uo pipefail
out=$(realpath -m "$1"); shift
mkdir -p "$out"; cd "$(git rev-parse --show-toplevel)"; here=experiments/2026-12-28-prompt-stack
(( $# )) || set -- base-1 tall-1 tall-2 base-2 drive-1 chunks-1 both-1 all-1 all-2 both-2 chunks-2 drive-2
declare -A version=([base]=3110838d417 [both]=79abb61e69b) profile=([base]=engine.json [tall]=engine.json [drive]=drive.json [chunks]=chunks.json [both]=both.json [all]=both.json)
for b in tall:tall-prompt-kernels drive:copies-during-prompts chunks:two-chunks-a-layer all:prompt-stack; do
    version[${b%%:*}]=$(git rev-parse "origin/exp/2026-12-28-${b#*:}") || exit 1
done
for arm; do
    kind=${arm%-*}; groups=sizes,mid,c1,c4
    [[ $kind != base && $kind != drive ]] && groups+=,arrive3
    grep -q "^done" "$out/$arm/client.txt" 2>/dev/null && continue
    [[ -e ~/copies-stop ]] && { echo "stopped before $arm"; exit 0; }
    echo "$(date -u +%T) $arm ${version[$kind]:0:11}"
    PROFILE=${profile[$kind]} $here/arm.sh "$arm" "${version[$kind]}" "$groups" "$out" > "$out/$arm.log" 2>&1
    tail -1 "$out/$arm.log"
done
echo "$(date -u +%T) all arms done"

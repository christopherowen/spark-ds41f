#!/usr/bin/env bash
# Boots in the given order: run.sh OUTDIR [ARM...]   An arm that has finished is skipped, so the script goes on where it
# stopped. Needs SONAR. GROUPS_ASKED: client.py's groups. Each arm is the one before it and one change more:
#   base    candidate-91 r10
#   tall    the 96-row prompt kernels
#   even    a long prompt's missing experts spread over the layers
#   gaps    less time between a layer's routes and its kernels
#   drive   slots that the drive writes, with more read ahead
#   all     chunks of 61,440 tokens while a prompt is alone
set -uo pipefail
out=$(realpath -m "$1"); shift
mkdir -p "$out"; cd "$(git rev-parse --show-toplevel)"; here=experiments/2026-12-28-prompt-stack
(( $# )) || set -- base-1 tall-1 tall-2 base-2
declare -A version=([base]=3110838d417) profile=([drive]=drive.json [all]=both.json)
for b in tall:tall-prompt-kernels even:even-misses gaps:prompt-gaps drive:prompt-stack all:prompt-stack; do
    version[${b%%:*}]=$(git rev-parse "origin/exp/2026-12-28-${b#*:}") || exit 1
done
for arm; do
    kind=${arm%-*}; groups=${GROUPS_ASKED:-sizes,c1,c4}
    grep -q "^done" "$out/$arm/client.txt" 2>/dev/null && continue
    [[ -e ~/copies-stop ]] && { echo "stopped before $arm"; exit 0; }
    echo "$(date -u +%T) $arm ${version[$kind]:0:11}"
    PROFILE=${profile[$kind]:-engine.json}; [[ $(getconf PAGESIZE) == 65536 ]] && PROFILE=${PROFILE%.json}-64k.json
    PROFILE=$PROFILE $here/arm.sh "$arm" "${version[$kind]}" "$groups" "$out" > "$out/$arm.log" 2>&1
    tail -1 "$out/$arm.log"
done
echo "$(date -u +%T) all arms done"

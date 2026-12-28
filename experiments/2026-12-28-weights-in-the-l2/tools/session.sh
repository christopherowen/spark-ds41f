#!/usr/bin/env bash
# The boots of the README, in their order: session.sh OUTDIR [ARM ...]     An arm that has a client.json is not run again, so a session can be interrupted
# between boots: it stops before the next boot when ~/weights-in-the-l2/stop exists.
set -uo pipefail
out=$1; shift; here=$(dirname "$(realpath "$0")"); arms=("$@")
(( ${#arms[@]} )) || arms=(before-1 fill-1 shared-1 shared-2 fill-2 before-2)
declare -A commit=([before]=3110838d417 [fill]=origin/exp/2026-12-28-prefetch-fill-rate [shared]=origin/exp/2026-12-28-shared-expert-before-routes)
for arm in "${arms[@]}"; do
    [[ -e ~/weights-in-the-l2/stop ]] && { echo "stopped before $arm"; exit 3; }
    [[ -s $out/$arm/client.json ]] && continue
    "$here/arm.sh" "$arm" "${commit[${arm%-*}]}" "${GROUPS_TIMED:-straight,four,mid,long}" "$out" | tail -4
    [[ -s $out/$arm/client.json ]] || { echo "$arm has no result"; exit 1; }
    date -u +%T
done
echo "session done"

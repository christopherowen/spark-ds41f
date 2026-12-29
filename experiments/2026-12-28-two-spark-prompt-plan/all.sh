#!/usr/bin/env bash
# On the head node, after setup.sh on both nodes: all.sh OUT ARM...   e.g. all.sh OUT off-1 on-1 on-2 off-2 last-1 last-2
# The arms in turn, without anything waiting for another machine. A failed arm ends it; so does the file OUT/stop, after an arm.
set -uo pipefail
out=$1; shift; mkdir -p "$out"
for arm in "$@"; do
    [[ -e $out/stop ]] && { echo "$(date -u +%T) told to stop"; exit; }
    "$(dirname "$0")/arm.sh" "$arm" "${arm%-*}" "${GROUPS_TO_RUN:-decode,prompts,beside}" "$out"
    [[ $(tail -1 "$out/$arm/client.txt" 2>/dev/null) == ok ]] || { echo "$(date -u +%T) $arm failed"; exit 1; }
done
echo "$(date -u +%T) all done"

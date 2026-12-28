#!/usr/bin/env bash
# arms.sh OUTDIR GROUPS PROFILE... : one boot after the other, named PROFILE-1, PROFILE-2, ...
out=$1 groups=$2; shift 2
declare -A count
for profile in "$@"; do
    count[$profile]=$(( ${count[$profile]:-0} + 1 ))
    bash "$(dirname "$0")/arm.sh" "$profile-${count[$profile]}" "$profile" "$groups" "$out"
done
echo "all arms done"

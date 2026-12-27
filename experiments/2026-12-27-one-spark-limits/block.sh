#!/usr/bin/env bash
# Every boot of the experiment, one after the other: block.sh OUTDIR
cd "$(dirname "$0")" || exit 1
while read -r name arm groups; do
    ./arm.sh "$name" "$arm" "$groups" "$1" < /dev/null
done <<'BOOTS'
base-1 base copy,c1,c4
skip-1 skip c1,c4
kv-to-slots-1 kv-to-slots c1,c4
copy30-1 copy30 copy,c1,c4
copy30-2 copy30 copy,c1,c4
kv-to-slots-2 kv-to-slots c1,c4
skip-2 skip c1,c4
base-2 base copy,c1,c4
gpu-marks-1 gpu-marks long
BOOTS

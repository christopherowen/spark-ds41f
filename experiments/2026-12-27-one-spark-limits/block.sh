#!/usr/bin/env bash
# Boots of the experiment, one after the other: block.sh OUTDIR [LIST]   (LIST: ideas, chunks or repeats)
cd "$(dirname "$0")" || exit 1
while read -r list name arm groups; do
    [[ $list == "${2:-ideas}" ]] || continue
    ./arm.sh "$name" "$arm" "$groups" "$1" < /dev/null
done <<'BOOTS'
ideas base-1 base copy,c1,c4
ideas skip-1 skip c1,c4
ideas kv-to-slots-1 kv-to-slots c1,c4
ideas copy30-1 copy30 copy,c1,c4
ideas copy30-2 copy30 copy,c1,c4
ideas kv-to-slots-2 kv-to-slots c1,c4
ideas skip-2 skip c1,c4
ideas base-2 base copy,c1,c4
ideas gpu-marks-1 gpu-marks long
ideas kv-to-slots-3 kv-to-slots c1,c4
repeats chunk-64k-3 chunk-64k short,c1,prefill,long,again
repeats kv-to-slots-4 kv-to-slots c1,c4
repeats copy30-3 copy30 c1,c4
repeats base-5 base copy,c1,c4
repeats start-marks-1 start-marks none
repeats gpu-marks-64k-1 gpu-marks-64k long
repeats gpu-marks-2 gpu-marks long
repeats chunk-64k-4 chunk-64k short,c1,prefill,long,again
chunks chunk-64k-1 chunk-64k short,c1,prefill,long,again
chunks base-3 base short,c1,prefill,long,again
chunks chunk-64k-2 chunk-64k short,c1,prefill,long,again
chunks base-4 base short,c1,prefill,long,again
BOOTS

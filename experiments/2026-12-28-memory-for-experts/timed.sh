#!/usr/bin/env bash
# The timed boots, alternating: timed.sh OUTDIR UNTIL   Two without the change, two with it and more slots.
# UNTIL (such as "20:20 UTC"): no boot starts that would still run then, by the longest so far (20 min at first).
# A boot whose client ended well in OUTDIR is not repeated.
cd "$(dirname "$0")" || exit 1
until=$(date -d "$2" +%s) || exit 1
longest=1200 first=1
for arm in base-1:base slots-1:slots base-2:base slots-2:slots; do
    grep -qx ok "$1/${arm%:*}/client.txt" 2>/dev/null && continue
    begun=$(date +%s)
    (( begun + longest <= until )) || { echo "not started for want of time: ${arm%:*}"; exit 3; }
    ./arm.sh "${arm%:*}" "${arm#*:}" straight,lite,four,mid,long,longer "$1"
    took=$(( $(date +%s) - begun ))
    echo "${arm%:*} took $took s"
    (( first || took > longest )) && longest=$took
    first=0
done

#!/usr/bin/env bash
# The timed boots, alternating: timed.sh OUTDIR   Two without the change, two with it and more slots.
cd "$(dirname "$0")" || exit 1
for arm in base-1:base slots-1:slots base-2:base slots-2:slots; do
    ./arm.sh "${arm%:*}" "${arm#*:}" straight,lite,four,mid,long,longer "$1"
done

#!/usr/bin/env bash
# limits.sh OUTDIR HOLDER [FRACTION...]: limit.py under several values of vm.percpu_pagelist_high_fraction, 0 is the kernel's default.
#
# CHANGES A SETTING OF THE NODE, and so runs only with NODE_OWNER_AGREED=yes. The old value comes back at the end, also after an
# error or Ctrl-C; the value is not saved, so a reboot restores it too. Without fractions it measures the node as it is and
# changes nothing. About 2 minutes a value; with PART=worst 20 seconds. Needs 25 GiB of free memory, no container, and the hold.
set -uo pipefail
out=$(realpath -m "$1") holder=$2 image=${IMAGE:-spark-ds41f:exp-candidate-91-r12}; shift 2
here=$(cd "$(dirname "$0")" && pwd) knob=/proc/sys/vm/percpu_pagelist_high_fraction; mkdir -p "$out"
[[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]] || { echo "the hold does not name $holder"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
measure() {
    timeout 400 docker run --rm --name freed-pages --pull=never --network=none --gpus all --memory=6g --memory-swap=6g --user "$(id -u):$(id -g)" \
        -v "$here:/exp:ro" -v "$out:/out" --entrypoint python3 "$image" /exp/limit.py "/out/limit-$1.json" ${PART:-} 2>&1 | tee "$out/limit-$1.txt"
}
old=$(< "$knob"); echo "$(date -u +%T) now $old"
if (( $# == 0 )); then measure "$old-as-it-is"; exit; fi
[[ ${NODE_OWNER_AGREED:-} == yes ]] || { echo "this changes $knob: it needs the owner's yes (NODE_OWNER_AGREED=yes)"; exit 1; }
restore() { echo "$old" | sudo -n tee "$knob" > /dev/null; echo "$(date -u +%T) restored: $(< "$knob")"; }
trap restore EXIT; trap 'exit 130' INT TERM HUP
i=0
for fraction in "$@"; do
    i=$((i + 1)); echo "$fraction" | sudo -n tee "$knob" > /dev/null && [[ $(< "$knob") == "$fraction" ]] || { echo "could not set $fraction"; exit 1; }
    echo "$(date -u +%T) run $i"; measure "$fraction-run$i" || exit 1
done

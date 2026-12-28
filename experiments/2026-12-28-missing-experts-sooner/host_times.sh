#!/usr/bin/env bash
# One boot each with the CPU's work noted, one request at a time: host_times.sh OUTDIR NAME=COMMIT|here...
set -uo pipefail
out=$1; shift
here=$(dirname "$(realpath "$0")")
for arm in "$@"; do HOST_TIMES=1 "$here/arm.sh" "${arm%%=*}" "${arm#*=}" straight "$out"; done
echo "all done"

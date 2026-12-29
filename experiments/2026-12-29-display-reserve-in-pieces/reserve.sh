#!/usr/bin/env bash
# reserve.sh [before AT:MIB | after MIB]: reserve.py on this node with the code before (OLD) and after this change (NEW).
# At most 2 GiB of the display's reserve and 3 GiB of ordinary memory for about 20 seconds.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
image=${IMAGE:-spark-ds41f:exp-candidate-91-r12} old=${OLD:-ae5f6e51511} new=${NEW:-HEAD}
file=packages/spark_ds41/spark_ds41/worker/display_carveout.py
here=$(mktemp -d "$PWD/cache/reserve-XXXXXX"); trap 'rm -rf "$here"' EXIT
git show "$old:$file" > "$here/old.py"; git show "$new:$file" > "$here/new.py"
git show "$new:experiments/2026-12-29-display-reserve-in-pieces/reserve.py" > "$here/reserve.py"
(( $(awk '/MemAvailable/{print int($2 / 1048576)}' /proc/meminfo) > 12 )) || { echo "too little memory available"; exit 3; }
for code in old new; do
    echo "== $code code, $(hostname), $(date -u +%FT%TZ)"
    docker run --rm --name "display-reserve-$$" --pull=never --network=none --gpus all --ipc host --memory=3g --memory-swap=3g \
        --cpuset-cpus="${CPUS:-0-4}" --pids-limit=512 -v "$here:/r:ro" -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$here/new.py:/usr/local/lib/python3.14/dist-packages/spark_ds41/worker/display_carveout.py:ro" \
        --entrypoint python3 "$image" /r/reserve.py "/r/$code.py" "$@" 2>&1 | grep -vE "^$|Importing|warn"
done

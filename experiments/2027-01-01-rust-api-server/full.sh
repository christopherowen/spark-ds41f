#!/usr/bin/env bash
# full.sh OUTDIR URL: the load that leaves the least memory (../2026-12-29-two-spark-memory-to-slots/after.py: three texts of a million tokens, a full context, the other names of the model), then images (images.py). About six minutes.
# For serve.sh as MORE, which adds the URL: MORE="$PWD/full.sh OUTDIR".
here=$(cd "$(dirname "$0")" && pwd); cd "$here/../.." || exit 1
python3 experiments/2026-12-29-two-spark-memory-to-slots/after.py "$2" "$1/after.json" packages && python3 "$here/images.py" "$2"

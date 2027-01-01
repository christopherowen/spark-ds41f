#!/usr/bin/env bash
# one-spark.sh OUTDIR URL: groups of eight requests (bursts.py), then the load that leaves the least memory (full.sh). About 16 minutes on one Spark. For serve.sh as MORE, which adds the URL.
here=$(cd "$(dirname "$0")" && pwd); cd "$here/../.." || exit 1
python3 "$here/bursts.py" docs "$2" && "$here/full.sh" "$1" "$2"

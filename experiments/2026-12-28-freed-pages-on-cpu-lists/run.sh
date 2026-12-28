#!/usr/bin/env bash
# run.sh OUTDIR HOLDER [PARTS]: lists.py on this node, about 4 minutes for all parts. Needs 25 GiB of free memory and no engine.
# HOLDER is the exact `holder` of ~/spark-hold.json under which it may run. Changes no setting of the node.
set -uo pipefail
out=$(realpath -m "$1") holder=$2 parts=${3:-sizes,decay,prompts} image=${IMAGE:-spark-ds41f:exp-candidate-91-r12}
here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$out"
[[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]] || { echo "the hold does not name $holder"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
timeout 900 docker run --rm --name freed-pages --pull=never --network=none --gpus all --memory=4g --memory-swap=4g --user "$(id -u):$(id -g)" \
    -v "$here:/exp:ro" -v "$out:/out" --entrypoint python3 "$image" /exp/lists.py /out/lists.json "$parts" 2>&1 | tee "$out/lists.txt"
code=${PIPESTATUS[0]}; echo "exit $code"; exit "$code"

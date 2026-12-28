#!/usr/bin/env bash
# study.sh NAME OUTDIR: the arrays of a recording and the expert guesser fitted on it (offline). No engine may run.
set -uo pipefail
out=$(realpath "$2/$1")
cd "$(git rev-parse --show-toplevel)"
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
hub=~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214
snapshot=$(ls -d "$hub"/snapshots/*/ | head -1)
for job in "unpack.py /out/all.pkl /out/client.json" "fit_experts.py /out/all.pkl /out/client.json"; do
    script=${job%% *}
    docker run --rm --name better-drafts-study --gpus all --network none --memory 100g --memory-swap 100g -v "$PWD/experiments/2026-12-28-better-draft-choice:/x:ro" \
        -v "$out:/out" -v "$hub:$hub:ro" -e PYTHONDONTWRITEBYTECODE=1 --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r6}" \
        /x/$job "$snapshot" "/out/${script%.py}.npz" 2>&1 | tee "$out/${script%.py}.txt"
done
ls -l "$out"

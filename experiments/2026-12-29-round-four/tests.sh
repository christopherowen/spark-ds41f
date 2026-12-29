#!/usr/bin/env bash
# tests.sh DIRECTORY SECONDS   The unit tests of this checkout's commit before its boot, on a node without an engine: about 10 minutes with 20 cores. It ends
#   by itself after SECONDS, with what is done by then.
#   side by side: the experts' list (two containers), the changed kernels with the prompt scores (two); then alone test_prompt_memory.py, which compares the
#   node's free memory, and test_deepseek_v41_tilelang_pdl.py, which needs a quiet GPU; at last tokenizer_memory.py, which decides nothing. Ends with 0 only if every file passed. Containers: proven-unit-*, its own only.
set -uo pipefail
out=$(realpath -m "${1:?DIRECTORY}") until=$(( $(date +%s) + ${2:?SECONDS} )); cd "$(dirname "$0")/../.." || exit 1; mkdir -p "$out" cache/unit-work
proven=experiments/2026-12-29-proven-for-candidate-91 commit=$(git rev-parse HEAD) bad=$out/failed; rm -f "$bad"
say() { echo "$(date -u +%T) $*" | tee -a "$out/tests.txt"; }
[[ -z $(docker ps -q) ]] || { say "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
warm=$(du -s ~/*/cache/unit-work/tilelang ~/*/*/cache/unit-work/tilelang 2> /dev/null | sort -n | tail -1 | cut -f2)
[[ -z $warm || -e cache/unit-work/tilelang ]] || cp -r "$warm" cache/unit-work/tilelang 2> /dev/null
run() {  # run NAME CPUS FILE...
    local name=$1 cpus=$2; shift 2
    local left=$(( until - $(date +%s) )); (( left > 20 )) || { say "$name: no time"; touch "$bad"; return; }
    CPUS=$cpus MEMORY=16g timeout --kill-after=30 "$left" bash $proven/unit.sh "$out/$name" "$commit" "$@" > "$out/$name.txt" 2>&1; local code=$?
    say "$name: exit $code, $(grep -E ' passed| failed' "$out/$name.txt" | tail -1)"; [[ $code == 0 ]] || touch "$bad"
}
mapfile -t experts < $proven/experts.txt; mapfile -t kernels < $proven/round-four.txt
kernels=($(printf '%s\n' "${kernels[@]}" | grep -vxFf $proven/experts.txt)); half=$(( (${#experts[@]} + 1) / 2 ))
run experts-1 0-4 "${experts[@]:0:half}" & run experts-2 5-9 "${experts[@]:half}" &
run kernels-1 10-14 "${kernels[@]:0:1}" & run kernels-2 15-19 "${kernels[@]:1}" &
wait
run prompt-memory 0-19 tests/test_prompt_memory.py
run pdl 0-19 tests/kernels/test_deepseek_v41_tilelang_pdl.py
# Decides nothing: what the API server keeps after a prompt of a million tokens, as it is and with the repair to try; and the image's files for the repair.
model=models--deepseek-ai--DeepSeek-V4.1-Flash-1214 hub=~/.cache/huggingface/hub
for way in as-it-is small; do
    (( until - $(date +%s) >= 80 )) || { say "tokenizer, $way: no time"; continue; }
    timeout --kill-after=10 90 docker run --rm --init --name round-four-tokenizer --pull=never --network=none --memory=12g -e MALLOC_ARENA_MAX=2 -e MALLOC_MMAP_THRESHOLD_=1048576 -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/opt/spark-ds41f/candidate/vllm \
        -v "$hub/$model:/hub/$model:ro" -v "$PWD:/r:ro" --entrypoint python3 -w /opt/spark-ds41f/candidate/vllm spark-ds41f:exp-candidate-91-r12 /r/experiments/2026-12-29-round-four/tokenizer_memory.py \
        "/hub/$model/snapshots/$(basename "$(ls -d $hub/$model/snapshots/* | head -1)")" /r/docs $way > "$out/tokenizer-$way.txt" 2>&1
    [[ -z $(docker ps -aq -f name=^round-four-tokenizer$) ]] || docker rm -f round-four-tokenizer > /dev/null
    say "tokenizer, $way"; grep -E " MiB|Error" "$out/tokenizer-$way.txt" | cut -c1-300 | tee -a "$out/tests.txt"
done
docker run --rm --pull=never --network=none --entrypoint tar spark-ds41f:exp-candidate-91-r12 -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers vllm/renderers tests/tokenizers_ > "$out/image-files.tar" 2> /dev/null
[[ ! -e $bad ]] && say "all passed" || { say "NOT ALL PASSED"; exit 1; }

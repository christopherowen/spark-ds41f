#!/usr/bin/env bash
# session.sh OUT_DIR   ten minutes on one node held for it: the first question on four and three Sparks, the tests of the expert kernels, then two Sparks and one
# Each step ends by itself; `touch OUT_DIR/stop` ends the session after the running step.
set -uo pipefail
out=$(realpath -m "$1"); mkdir -p "$out"; cd "$(git rev-parse --show-toplevel)"
run=experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh tool=2026-12-29-dead-expert-rows/dead_rows.py
if [[ -z ${IMAGE:-} ]]; then  # the first of these that the node has
    for IMAGE in spark-ds41f:exp-candidate-91-r15-locked spark-ds41f:exp-candidate-91-r12; do docker image inspect "$IMAGE" > /dev/null 2>&1 && break; done
fi
echo "image $IMAGE" | tee -a "$out/steps.txt"
export IMAGE BASE_COMMIT=de15338cd45 BASE_FILES=moe AB_BLOCKS=5
MODEL_DIR=$(ls -d "$HOME"/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/* | head -1); export MODEL_DIR
step() {
    [[ -e $out/stop ]] && { echo "$(date -u +%T) stopped before $1" | tee -a "$out/steps.txt"; exit; }
    echo "$(date -u +%T) $1" | tee -a "$out/steps.txt"; shift; "$@" > "$out/last.log" 2>&1; echo "$(date -u +%T) exit $?" | tee -a "$out/steps.txt"
    docker rm -f kernel-limits > /dev/null 2>&1  # a step that ran out of time leaves its container, whose name the next one needs
}
step four env TURNS="48:48 48:144 96:96" timeout 200 $run "$out/four.jsonl" $tool 4 6:1 6:2 6:6 24:1 24:2 24:6
step three timeout 120 $run "$out/three.jsonl" $tool 3 6:1 6:2 6:6 24:1
step tests env -u MODEL_DIR timeout 280 $run "$out/tests.txt" test tests/kernels/moe/test_deepseek_v41_tilelang_moe.py -k "decode or 1bit or combine or one_bit"
step two timeout 120 $run "$out/two.jsonl" $tool 2 6:1 6:2 6:6
step one timeout 150 $run "$out/one.jsonl" $tool 1 6:1 6:2 6:6
step order env -u MODEL_DIR timeout 240 $run "$out/order.txt" test -p tests.kernels.deepseek_v41_pdl_sources tests/kernels/test_deepseek_v41_tilelang_pdl.py tests/kernels/test_deepseek_v41_tilelang_constant_reads.py tests/v1/worker/test_prepare_kernels.py
echo "$(date -u +%T) DONE" | tee -a "$out/steps.txt"

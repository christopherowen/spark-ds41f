#!/usr/bin/env bash
# tests.sh OUTDIR   The unit tests beside the change, on this node, with this checkout's spark_ds41 over the image's.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"; repo=$PWD; mkdir -p "$1"; out=$(cd "$1" && pwd)
read -r -a model < <(python3 - <<'P'
import sys; sys.path.insert(0, "scripts"); import release_tests as r
m, p = r.served_model(); print(p, *[f"{a}:{b}:ro" for a, b in m])
P
)
snap=${model[0]}; mounts=(); for m in "${model[@]:1}"; do mounts+=(-v "${m/#\~/$HOME}"); done
part() {
  local n=$1; shift; mkdir -p "$out/$n"
  docker run --rm --name "long-copies-tests-$n" --gpus all --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory=28g \
    -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram -e DIRECT_IO_TEST_DIR=/c/direct -e READER_TEST_DIR=/c -e DS41F_SNAPSHOT="$snap" \
    -v "$repo/scripts/release_tests:/b:ro" -v "$out/$n:/c" "${mounts[@]}" \
    -v "$repo/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$repo/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" \
    -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint python3 spark-ds41f:exp-candidate-91-r7 \
    -m pytest -q -rfE -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models --continue-on-collection-errors --basetemp=/c/tmp "$@" > "$out/$n.txt" 2>&1
  echo "$n exit $? $(tail -1 "$out/$n.txt")" | tee -a "$out/summary.txt"
}
git log -1 --format="commit %h" > "$out/summary.txt"
M=tests/kernels/moe
part pool $M/test_expert_pool_optimizations.py $M/test_copied_text.py &
part fast $M/test_expert_pool_fast_decode.py $M/test_expert_idle_reads.py $M/test_expert_first_fill.py tests/test_native_reader_failures.py &
part memory $M/test_tp12_vision_and_mem.py tests/v1/attention/test_deepseek_v41_ced_metadata.py tests/test_lite.py &
part price tests/v1/spec_decode/test_adaptive_verification.py tests/v1/core/test_copy_drafts_scheduler.py &
wait

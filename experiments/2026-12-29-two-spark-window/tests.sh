#!/usr/bin/env bash
# tests.sh OUTDIR IMAGE PART...   (parts: pool, fast, memory, kernels, window, host)
# The unit tests beside this branch's changes, the named parts side by side, with this checkout's spark_ds41 over the image's. No engine may run.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"; repo=$PWD; mkdir -p "$1"; out=$(realpath "$1"); image=$2; shift 2
read -r -a model < <(python3 - <<'P2'
import sys; sys.path.insert(0, "scripts"); import release_tests as r
m, p = r.served_model(); print(p, *[f"{a}:{b}:ro" for a, b in m])
P2
)
snap=${model[0]}; mounts=(); for m in "${model[@]:1}"; do mounts+=(-v "${m/#\~/$HOME}"); done
M=tests/kernels/moe
declare -A files=(
    [pool]="$M/test_expert_pool_optimizations.py $M/test_expert_pool_prefill_plan.py $M/test_prompt_victims.py"
    [fast]="$M/test_expert_pool_fast_decode.py $M/test_expert_idle_reads.py $M/test_expert_first_fill.py tests/test_native_reader_failures.py tests/test_expert_guess.py"
    [memory]="$M/test_tp12_vision_and_mem.py $M/test_deepseek_v41_expert_slots.py tests/models/deepseek_v4_1/test_expert_hotlist_and_fast_lookahead.py tests/test_lite.py"
    [kernels]="$M/test_deepseek_v41_tilelang_moe.py $M/test_tilelang_moe_column_strips.py"
    [window]="tests/v1/core/test_shared_window.py tests/v1/core/test_ends_on_drive.py tests/v1/core/test_ced_prefix_window.py"
    [host]="tests/test_host_memory_for_kernels.py")
part() {
  local n=$1; mkdir -p "$out/$n"
  docker run --rm --name "two-spark-tests-$n" --gpus all --ipc host --cap-add IPC_LOCK --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory=28g --memory-swap=28g --network none \
    -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram -e DIRECT_IO_TEST_DIR=/c/direct -e READER_TEST_DIR=/c -e DS41F_SNAPSHOT="$snap" \
    -v "$repo/scripts/release_tests:/b:ro" -v "$out/$n:/c" "${mounts[@]}" \
    -v "$repo/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$repo/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" \
    -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint python3 "$image" \
    -m pytest -q -rfE -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models --continue-on-collection-errors --basetemp=/c/tmp ${files[$n]} > "$out/$n.txt" 2>&1
  local code=$?
  echo "$n exit $code $(tail -1 "$out/$n.txt")" | tee -a "$out/summary.txt"
  return $code
}
git log -1 --format="commit %h" > "$out/summary.txt"
for n in "$@"; do [[ -n ${files[$n]:-} ]] || { echo "no part $n"; exit 1; }; done
trap 'docker rm -f "${@/#/two-spark-tests-}" > /dev/null 2>&1; exit 1' TERM INT HUP  # out of time
jobs=(); for n in "$@"; do part "$n" & jobs+=($!); done
failed=0; for job in "${jobs[@]}"; do wait $job || failed=1; done
for n in "$@"; do sudo -n rm -rf "${out:?}/$n"; done  # the parts' kernel caches
exit $failed

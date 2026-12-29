#!/usr/bin/env bash
# tests.sh OUTDIR [IMAGE]   The unit tests beside the change, with this checkout's spark_ds41 over the image's. No engine may run.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"; repo=$PWD; mkdir -p "$1"; out=$(realpath "$1"); image=${2:-spark-ds41f:exp-candidate-91-r12}
read -r -a model < <(python3 - <<'P'
import sys; sys.path.insert(0, "scripts"); import release_tests as r
m, p = r.served_model(); print(p, *[f"{a}:{b}:ro" for a, b in m])
P
)
snap=${model[0]}; mounts=(); for m in "${model[@]:1}"; do mounts+=(-v "${m/#\~/$HOME}"); done
part() {
  local n=$1; shift; mkdir -p "$out/$n"
  docker run --rm --name "pair-counts-tests-$n" --gpus all --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory=28g --network none \
    -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram -e DIRECT_IO_TEST_DIR=/c/direct -e READER_TEST_DIR=/c -e DS41F_SNAPSHOT="$snap" \
    -v "$repo/scripts/release_tests:/b:ro" -v "$out/$n:/c" "${mounts[@]}" \
    -v "$repo/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$repo/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" \
    -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint python3 "$image" \
    -m pytest -q -rfE -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models --continue-on-collection-errors --basetemp=/c/tmp "$@" > "$out/$n.txt" 2>&1
  local code=$?
  echo "$n exit $code $(tail -1 "$out/$n.txt")" | tee -a "$out/summary.txt"
  return $code
}
git log -1 --format="commit %h" > "$out/summary.txt"
M=tests/kernels/moe jobs=()
part pool $M/test_expert_pool_optimizations.py $M/test_expert_pool_prefill_plan.py $M/test_prompt_victims.py $M/test_expert_pool_moves.py & jobs+=($!)
part fast $M/test_expert_pool_fast_decode.py $M/test_expert_idle_reads.py $M/test_expert_first_fill.py tests/test_native_reader_failures.py tests/test_expert_guess.py & jobs+=($!)
part memory $M/test_tp12_vision_and_mem.py $M/test_deepseek_v41_expert_slots.py tests/models/deepseek_v4_1/test_expert_hotlist_and_fast_lookahead.py tests/test_lite.py & jobs+=($!)
failed=0; for job in "${jobs[@]}"; do wait $job || failed=1; done
exit $failed

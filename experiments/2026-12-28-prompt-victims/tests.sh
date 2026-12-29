#!/usr/bin/env bash
# tests.sh COMMIT OUTDIR [PART...]   The unit tests beside the changes with that commit's spark_ds41 over the image's: by default all
# three parts, side by side, about five minutes. No engine may run. OUTDIR/PART keeps what a part's tests write (kernels, rows).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1; commit=$1; mkdir -p "$2"; out=$(realpath "$2"); shift 2; (( $# )) || set -- pool fast memory
image=spark-ds41f:exp-candidate-91-r12 source=$PWD/cache/prompt-victims/tests-$commit
mkdir -p "$source" && git archive "$commit" packages/spark_ds41 scripts/release_tests | tar -x -C "$source" || exit 1
read -r -a model < <(python3 - <<'P'
import sys; sys.path.insert(0, "scripts"); import release_tests as r
m, p = r.served_model(); print(p, *[f"{a}:{b}:ro" for a, b in m])
P
)
snap=${model[0]}; mounts=(); for m in "${model[@]:1}"; do mounts+=(-v "${m/#\~/$HOME}"); done
part() {
  local n=$1; shift; mkdir -p "$out/$n"; local files=()
  for f in "$@"; do [[ -e $source/packages/spark_ds41/$f ]] && files+=("$f") || echo "$n: $commit has no $f" | tee -a "$out/summary.txt"; done
  docker run --rm --name "prompt-victims-tests-$n" --gpus all --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory=28g --network none \
    -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram -e DIRECT_IO_TEST_DIR=/c/direct -e READER_TEST_DIR=/c -e DS41F_SNAPSHOT="$snap" \
    -v "$source/scripts/release_tests:/b:ro" -v "$out/$n:/c" "${mounts[@]}" \
    -v "$source/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$source/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" \
    -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint python3 "$image" \
    -m pytest -q -rfE -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models --continue-on-collection-errors --basetemp=/c/tmp "${files[@]}" > "$out/$n.txt" 2>&1
  local code=$?
  echo "$n exit $code $(tail -1 "$out/$n.txt")" | tee -a "$out/summary.txt"
  return $code
}
M=tests/kernels/moe jobs=()
declare -A parts=(
  [idle]="$M/test_expert_idle_reads.py"
  [pool]="$M/test_expert_pool_optimizations.py $M/test_expert_pool_prefill_plan.py tests/kernels/attention/test_deepseek_v41_ced_replay.py"
  [fast]="$M/test_prompt_victims.py $M/test_expert_pool_fast_decode.py $M/test_expert_idle_reads.py $M/test_expert_first_fill.py tests/test_native_reader_failures.py tests/test_expert_guess.py tests/v1/attention/test_deepseek_v41_ced_metadata.py"
  [memory]="$M/test_tp12_vision_and_mem.py $M/test_deepseek_v41_expert_slots.py tests/models/deepseek_v4_1/test_expert_hotlist_and_fast_lookahead.py tests/test_lite.py")
echo "commit $commit" > "$out/summary.txt"
for n in "$@"; do part "$n" ${parts[$n]} & jobs+=($!); done
failed=0; for job in "${jobs[@]}"; do wait $job || failed=1; done
exit $failed

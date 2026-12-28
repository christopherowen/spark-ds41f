#!/usr/bin/env bash
# tests.sh OUTDIR HOLDER [IMAGE]   The unit tests of the files that the fixes change, with this checkout's spark_ds41 over
# the image's. Takes one node without a container, under a hold that names HOLDER. The memory tests run alone and first,
# because they compare the node's free memory before and after. The tests of saved conversations live in the
# repository's own tests/ and run from there.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"; repo=$PWD; mkdir -p "$1"; out=$(realpath "$1") holder=$2 image=${3:-spark-ds41f:exp-candidate-91-r12}
[[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]] || { echo "the hold does not name $holder"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
[[ -z $(git status --porcelain --untracked-files=no) ]] || { echo "the checkout has local changes"; exit 1; }
read -r -a model < <(python3 - <<'P'
import sys; sys.path.insert(0, "scripts"); import release_tests as r
m, p = r.served_model(); print(p, *[f"{a}:{b}:ro" for a, b in m])
P
)
snap=${model[0]}; mounts=(); for m in "${model[@]:1}"; do mounts+=(-v "${m/#\~/$HOME}"); done
part() {
  local n=$1; shift; mkdir -p "$out/$n"
  timeout 1500 docker run --rm --name "candidate-fixes-$n" --gpus all --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory=30g --network none \
    -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram -e DIRECT_IO_TEST_DIR=/c/direct -e READER_TEST_DIR=/c -e DS41F_SNAPSHOT="$snap" \
    -v "$repo/scripts/release_tests:/b:ro" -v "$out/$n:/c" "${mounts[@]}" \
    -v "$repo/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$repo/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" \
    -v "$repo:/repo:ro" -w "${work:-/opt/spark-ds41f/candidate/spark_ds41}" --entrypoint python3 "$image" \
    -m pytest -q -rfE -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models --continue-on-collection-errors --basetemp=/c/tmp "$@" > "$out/$n.txt" 2>&1
  local code=$?
  echo "$(date -u +%T) $n exit $code $(tail -1 "$out/$n.txt")" | tee -a "$out/summary.txt"
  return $code
}
{ git log -1 --format="commit %H"; echo "image $image"; date -u +%FT%TZ; } > "$out/summary.txt"
K=tests/kernels failed=0 jobs=()
began=$(date +%s)
part memory tests/test_prompt_memory.py || failed=1
beside=$(docker events --since "$began" --until "$(date +%s)" --filter event=start --format '{{.Actor.Attributes.name}}' | grep -vx candidate-fixes-memory)
[[ -z $beside ]] || { echo "the memory tests do not count, another container ran beside them: $beside" | tee -a "$out/summary.txt"; failed=1; }
part constants $K/test_deepseek_v41_tilelang_constant_reads.py & jobs+=($!)
part experts $K/moe/test_tilelang_moe_column_strips.py $K/moe/test_deepseek_v41_tilelang_moe.py & jobs+=($!)
part index-head $K/attention/test_deepseek_v41_candidate_blocks.py $K/quantization/test_deepseek_v41_tilelang_vocab.py tests/v1/worker/test_dspark_greedy_markov.py & jobs+=($!)
part drive tests/v1/worker/test_drive_save_imports.py tests/v1/worker/test_nvme_inflight_d2h.py tests/v1/core/test_kv_offload_prefill_segments.py & jobs+=($!)
work=/repo part offload tests/test_kv_nvme_offload.py tests/test_nvme_sparse_kv_levers.py tests/test_kv_saved_slots.py & jobs+=($!)
for job in "${jobs[@]}"; do wait "$job" || failed=1; done
exit $failed

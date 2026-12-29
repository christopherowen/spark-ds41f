#!/usr/bin/env bash
# tests.sh OUTDIR IMAGE   The unit tests of the head in two halves, on one node with a free GPU: this checkout's spark_ds41 over the image's. No engine may run.
# "rule" goes first: whether any kernel reads as constant memory what the kernel launched just before writes, for the new kernels and the old ones.
set -uo pipefail
out=$(realpath -m "$1") image=$2; cd "$(git rev-parse --show-toplevel)"; repo=$PWD; mkdir -p "$out"
[[ -z $(docker ps -q) ]] || { echo "a container runs"; exit 1; }
read -r -a model < <(python3 - <<'P'
import sys; sys.path.insert(0, "scripts"); import release_tests as r
m, p = r.served_model(); print(p, *[f"{a}:{b}:ro" for a, b in m])
P
)
snap=${model[0]}; mounts=(); for m in "${model[@]:1}"; do mounts+=(-v "${m/#\~/$HOME}"); done
part() {
  local n=$1; shift; mkdir -p "$out/$n"
  docker run --rm --name "two-pass-head-$n" --gpus all --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory=40g --network none \
    -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e TILELANG_CACHE_DIR=/c/tilelang -e DS41F_SNAPSHOT="$snap" \
    -v "$repo/scripts/release_tests:/b:ro" -v "$out/$n:/c" "${mounts[@]}" \
    -v "$repo/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$repo/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" \
    -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint python3 "$image" \
    -m pytest -q -rfE -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models --basetemp=/c/tmp "$@" > "$out/$n.txt" 2>&1
  local code=$?
  echo "$n exit $code $(tail -1 "$out/$n.txt")" | tee -a "$out/summary.txt"
  return $code
}
{ date -u +%FT%TZ; git log -1 --format="commit %H"; git status --porcelain; } > "$out/summary.txt"
K=tests/kernels Q=tests/kernels/quantization W=tests/v1/worker
part rule $K/test_deepseek_v41_tilelang_constant_reads.py || exit 1
part head -p tests.kernels.deepseek_v41_pdl_sources $Q/test_deepseek_v41_tilelang_head_halves.py $Q/test_deepseek_v41_tilelang_vocab.py $K/test_deepseek_v41_tilelang_pdl.py || exit 1
part one $W/test_gpu_sink.py $W/test_gpu_shard_grammar.py $W/test_gpu_sampler_extensions.py $W/test_dead_rows.py $W/test_display_carveout.py $W/gpu/test_greedy_verification.py tests/test_lite.py

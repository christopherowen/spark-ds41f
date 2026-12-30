# Candidate 92 revision 6

Built from `752b1febd52238f863577521bdfd3164bfc6b02d`, based on revision 5 at
`acc11095e5b4abb7f4c92a465927d6c5894c2eb2`. The package tree matches
`c9e64bc9706763da630ce1b6cebf65f9600ffe33`. The [build receipt](image-r6.json)
identifies the image. This check uses the installed package on dgx4
without a development mount. The experiment source, specific candidate
image and any future release are separate configurations.

## Build and verification

* Default doctor, 28 candidate profiles and the isolated profile passed.
  The ordered patch sets were applied to a fresh build tree
  `.work/build/vllm-770a0d5eab90-b69efdfb`. Build check passed.
  The release test catalogue checked 357 files. Of these 257 are in the
  gate and 100 are excluded. The check found no problems.
* The host suite ran 1,400 tests in 66.405 seconds. The two hardware
  skips passed inside the image. Both prebuilt native readers loaded
  at the required paths, Engram ABI 10 and expert ABI 15.
* In the image, 659 GPU tests passed in 696.80 seconds with 94 warnings.
  One test requires two CUDA devices and was skipped. The lowest sampled
  available memory was 88.04 GiB. This was the focused test set.
  The broader r2 validation is recorded in [revision 2](verification.md).

The commands assume the site's isolated checkout and maps described
in revision 2. Verify the reservation, free space and idle state before
each operation. Read both plans, including the target, live state and
shape, before applying. The image tag must be unused before building.

```bash
set -eu -o pipefail
root="$HOME/spark-lab/agents/candidate-92-r1"
dir="$root/spark-ds41f"
out="$root/r6"
p=experiments/2026-12-29-candidate-92
profile="$p/smoke/tp1.json"
engine=spark-ds41f-c92-r6
export PYTHONDONTWRITEBYTECODE=1
source_revision=752b1febd52238f863577521bdfd3164bfc6b02d
image=spark-ds41f:exp-candidate-92-r6
pkg=de27060bc8f58a1860a7b7c7efc52c8f5eef0a6e3ffcb3510d62621b3587a92a
cd "$dir"
git checkout -q --detach "$source_revision"
test -z "$(git status --porcelain)"
git diff --check 2ca30ce13f1 HEAD
mkdir -p "$out" cache/smoke-kv cache/r6-work cache/host-tmp
bin/spark doctor
for f in "$p"/tp*.json "$profile"; do
    bin/spark --cluster-config "$f" doctor
done
bin/spark --cluster-config "$p/tp1.json" build prepare
bin/spark --cluster-config "$p/tp1.json" build check | tee "$out/build-check.log"
ctx=$(awk '/^build inputs OK: /{print $NF}' "$out/build-check.log")
python3 -B scripts/release_tests.py check "$ctx/src/vllm" 770a0d5eab903ce8c34f7fd24334cb190dabae94 HEAD
python3 -B -m unittest discover -s tests -p 'test_*.py'
bin/spark --cluster-config "$p/tp1.json" build image
bin/spark --cluster-config "$p/tp1.json" build image --apply
docker image inspect -f '{{.Id}}' "$image" | tee "$out/id"
test "$(docker image inspect -f '{{index .Config.Labels "local.spark-ds41f.spark_ds41.tree"}}' "$image")" = "$pkg"
test "$(git rev-parse HEAD)" = "$source_revision"
test "$(docker image inspect -f '{{.Id}}' "$image")" = "$(cat "$out/id")"
docker run --rm -i --pull=never --network=none --gpus all --entrypoint python3 "$image" - <<'PY' | tee "$out/native.log"
from spark_ds41.engram_rows import _native as rows
from spark_ds41.expert_slots import _native as pool
from pathlib import Path
for name,mod,expected in [("engram",rows,10),("expert",pool,15)]:
    path=mod._prebuilt_target()
    assert path is not None, name
    lib=mod.load()
    assert lib.ABI_VERSION==expected and Path(lib.__file__).samefile(path)
    print(name,lib.ABI_VERSION,path)
assert hasattr(pool.load(),"read_until_mark")
print("read_until_mark present")
import inspect
from spark_ds41.expert_slots.cache import GlobalExpertSlotPool, PooledLayerSlotView
assert "Cannot reuse pending expert slot" in inspect.getsource(GlobalExpertSlotPool.allocate_slots)
assert "p.bg_slot_to_key.pop(bg_slot" in inspect.getsource(PooledLayerSlotView._run_resident_first_decode)
from spark_ds41.scheduler.long_chunks import LongChunks
assert hasattr(LongChunks, "for_engine")
from spark_ds41.spec_decode.acceptance_estimator import OnlineAcceptanceEstimator
assert hasattr(OnlineAcceptanceEstimator,"reset_after_warmup")
print("r6 paths present")
PY
docker run --rm --name c92-r6-host-runtime --pull=never --network=none --gpus all --ipc host \
    --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory=32g --memory-swap=32g \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TMPDIR=/scratch -e OMP_NUM_THREADS=8 \
    -v "$dir/tests:/host/tests:ro" -v "$dir/cache/host-tmp:/scratch" -w /host --entrypoint python3 "$image" \
    -m unittest -v tests.test_kv_nvme_offload.TestDS41NVMeKVOffload.test_native_cuda_uring_roundtrip_fault_and_lifecycle \
    tests.test_nvme_sparse_kv_levers.TestNVMeSparseKVLevers.test_model_state_cudagraph_case 2>&1 | tee "$out/host-runtime.log"
a="$out/gpu"; test ! -e "$a";mkdir "$a"
hub=$HOME/.cache/huggingface/hub
model=models--deepseek-ai--DeepSeek-V4.1-Flash-1214
snapshot=8108c1f477ea07125394e8be834696f6f9b13cfe
date -u +%FT%TZ > "$a/test-begin.txt"
(while true; do awk -v t="$(date -u +%s.%3N)" '/MemAvailable/{m=$2}/SwapTotal/{s=$2}/SwapFree/{print t,m,s-$2}' /proc/meminfo; sleep .50; done) > "$a/live.mem" & sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
docker run --rm --name "$engine-tests" --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --cpuset-cpus=0-4,10-14 --memory=40g --memory-swap=40g --pids-limit=4096 \
    -v "$dir/cache/r6-work:/c" -v "$hub/$model:$hub/$model:ro" -v "$hub/blobs:$hub/blobs:ro" -w /opt/spark-ds41f/candidate/spark_ds41 \
    -e XDG_CACHE_HOME=/c/xdg -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/opt/spark-ds41f/candidate/spark_ds41:/opt/spark-ds41f/candidate/vllm \
    -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram-rows -e DIRECT_IO_TEST_DIR=/c/direct-io -e READER_TEST_DIR=/c \
    -e DS41F_SNAPSHOT="$hub/$model/snapshots/$snapshot" -e OMP_NUM_THREADS=8 \
    --entrypoint python3 "$image" -m pytest -q -rfs --tb=short -p no:cacheprovider --disable-warnings \
    tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py::test_drafter_head_of_many_rows_matches_the_narrow_tiles \
    tests/kernels/moe/test_tilelang_moe_column_strips.py tests/kernels/moe/test_expert_pool_fast_decode.py \
    tests/kernels/moe/test_expert_pool_optimizations.py tests/kernels/moe/test_expert_pool_moves.py \
    tests/kernels/moe/test_expert_pool_prefill_plan.py tests/kernels/moe/test_prompt_victims.py \
    tests/kernels/moe/test_copied_text.py tests/kernels/moe/test_expert_idle_reads.py \
    tests/kernels/moe/test_expert_first_fill.py tests/kernels/moe/test_expert_start_without_reading.py \
    tests/test_native_reader_failures.py tests/test_expert_guess.py \
    tests/v1/spec_decode/test_acceptance_estimator.py tests/v1/spec_decode/test_adaptive_verification.py tests/v1/spec_decode/test_copy_drafts.py \
    tests/test_prompt_memory.py tests/models/test_engram_rows_of_long_chunks.py \
    tests/test_cluster_features.py tests/v1/core/test_long_chunks.py \
    tests/v1/core/test_prefill_layer_segments.py tests/v1/core/test_shared_window.py \
    tests/v1/core/test_kv_offload_replay_alignment.py tests/v1/core/test_prefill_pause_only_for_work.py 2>&1 | tee "$a/test.log" | tail -24
date -u +%FT%TZ > "$a/test-end.txt"
test -z "$(docker ps -q)"
```

## Isolated TP1 smoke

The plans covered only the new TP1 engine on dgx4. The
[14 answers](tp1-smoke-r6.json) matched the known prompt lengths,
output lengths and text hash prefixes in revision 5, including the
longest input of 138,574 tokens. All error counters were zero, including
partial slot returns. The configuration used 5,903 slots and a
30-draft copy ceiling. Startup and serving minima were 4.63
and 3.71 GiB with peak system swap in use of
380 and 380 MiB. The client sampled
a minimum of 3.54 GiB. The client used the same saved 21 documents
from commit 917ff6c7bd00e2726c737f31aed6adbd2b793660. The engine
and guard stopped, huge pages were released and only the disposable
KV files were removed. Other shapes remain unqualified by this check.

```bash
a="$out/smoke"
mkdir -p "$a"
bin/spark --cluster-config "$profile" build check
bin/spark --cluster-config "$profile" doctor
bin/spark --cluster-config "$profile" cluster start --unqualified-shape
bin/spark --cluster-config "$profile" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$profile" doctor --live
( cd "$root/client" && timeout 620 python3 -B "$dir/experiments/2026-12-28-memory-for-experts/client.py" http://127.0.0.1:8000 "$a/client.json" mid,long,longer )
python3 -B experiments/2026-12-28-one-spark-gains/same.py experiments/2026-12-28-one-spark-gains/results/stack/base-2/client.json "$a/client.json"
bin/spark --cluster-config "$profile" cluster stop --remove
bin/spark --cluster-config "$profile" cluster stop --remove --apply
```

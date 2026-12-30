# Candidate 92 revision 7 trial

Built from `9f75204c22f707a0e2df1b33eb28807c8a42dbde`, based on the verified
revision 6 at `3e50227da7fb0927b2af191fd3612c28da422e81`. The [build receipt](image-r7.json)
identifies the image. Its installed spark_ds41 package label is
`75086e517bab1a0fd29df85f3d7aef39304ee476b6337a717c8beb4b8f6dffde`.
The only scheduling change is the split on the final pass of an unplanned
long prompt. The selected upstreams and their patch stacks did not change.
The TP1 timing branch and this package have the same expert code. The
package also carries the revision 6 sharded draft projection and its test.
This check used the installed package on dgx4 with no source mount.

## Build and verification

* Default doctor, 28 candidate profiles and the single-node smoke profile
  passed. The ordered patch sets were applied from the pinned upstreams
  in `.work/build/vllm-770a0d5eab90-1dd6b98b`. Build check passed.
  The release test catalogue checked 357 files, 257 in the gate and
  100 excluded, with no problems found.
* The host suite ran 1,400 tests in 71.033 seconds with two hardware skips.
  Both skipped tests passed inside the image. The prebuilt readers loaded
  from the installed paths at Engram ABI 10 and expert ABI 15.
* In the packaged regression set, 668 passed in 696.17 seconds with 94 warnings.
  One adaptive verification test requires two CUDA devices and was skipped.
  Minimum observed available memory during this check was 87.83 GiB.
  See [revision 2](verification.md) for the broader suite on that revision.

These commands assume the site's isolated checkout and maps described
in revision 2. Verify the reservation, free space and idle state before
each operation. Read the build plan, and verify live state, target and
shape on both runtime plans before applying. Use a new image tag.

```bash
set -eu -o pipefail
root="$HOME/spark-lab/agents/candidate-92-r1"
dir="$root/spark-ds41f"
out="$root/r7"
p=experiments/2026-12-29-candidate-92
profile="$p/smoke/tp1.json"
engine=spark-ds41f-c92-r7
export PYTHONDONTWRITEBYTECODE=1
source_revision=9f75204c22f707a0e2df1b33eb28807c8a42dbde
image=spark-ds41f:exp-candidate-92-r7
pkg=75086e517bab1a0fd29df85f3d7aef39304ee476b6337a717c8beb4b8f6dffde
cd "$dir"
test ! -e "$out"
test -z "$(docker image ls -q "$image")"
git checkout -q --detach "$source_revision"
test -z "$(git status --porcelain)"
git diff --check 2ca30ce13f1 HEAD
mkdir -p "$out" cache/smoke-kv cache/r7-work cache/host-tmp
mkdir "$out/doctors"
bin/spark doctor 2>&1 |tee "$out/doctors/default"
for f in "$p"/tp*.json "$profile"; do
    bin/spark --cluster-config "$f" doctor 2>&1 | tee "$out/doctors/${f//\//_}"
done
bin/spark --cluster-config "$p/tp1.json" build prepare 2>&1 |tee "$out/prepare.log"|tail -4
bin/spark --cluster-config "$p/tp1.json" build check | tee "$out/build-check.log"
ctx=$(awk '/^build inputs OK: /{print $NF}' "$out/build-check.log")
python3 -B scripts/release_tests.py check "$ctx/src/vllm" 770a0d5eab903ce8c34f7fd24334cb190dabae94 HEAD 2>&1 |tee "$out/release-check.log"
python3 -B -m unittest discover -s tests -p 'test_*.py' 2>&1 |tee "$out/host.log"| tail -7
bin/spark --cluster-config "$p/tp1.json" build image |tee "$out/build.plan"
test "$(git rev-parse HEAD)" = "$source_revision"
test -z "$(docker image ls -q "$image")"
test "$(find "$out/doctors" -name '*' -type f |wc -l)" = 30
grep -q '0 problems' "$out/release-check.log"
grep -q '^OK' "$out/host.log"
grep -Fq -- "--tag $image " "$out/build.plan"
bin/spark --cluster-config "$p/tp1.json" build image --apply 2>&1 |tee "$out/build.log" |tail -18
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
from spark_ds41.expert_slots.cache import _wave_limit
from types import SimpleNamespace
assert _wave_limit(48,58543,8,False,SimpleNamespace(later_chunk=True,whole_layers=20),17) == 8
from spark_ds41.scheduler.long_chunks import LongChunks
assert hasattr(LongChunks, "for_engine")
from spark_ds41.spec_decode.acceptance_estimator import OnlineAcceptanceEstimator
assert hasattr(OnlineAcceptanceEstimator,"reset_after_warmup")
print("r7 paths present")
PY
docker run --rm --name c92-r7-host-runtime --pull=never --network=none --gpus all --ipc host \
    --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory=32g --memory-swap=32g \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TMPDIR=/scratch -e OMP_NUM_THREADS=8 \
    -v "$dir/tests:/host/tests:ro" -v "$dir/cache/host-tmp:/scratch" -w /host --entrypoint python3 "$image" \
    -m unittest -v tests.test_kv_nvme_offload.TestDS41NVMeKVOffload.test_native_cuda_uring_roundtrip_fault_and_lifecycle \
    tests.test_nvme_sparse_kv_levers.TestNVMeSparseKVLevers.test_model_state_cudagraph_case 2>&1 | tee "$out/host-runtime.log"
test "$(git rev-parse HEAD)" = "$source_revision"
test "$(docker image inspect -f '{{.Id}}' "$image")" = "$(cat "$out/id")"
test "$(docker image inspect -f '{{index .Config.Labels "local.spark-ds41f.spark_ds41.tree"}}' "$image")" = "$pkg"
a="$out/gpu"; test ! -e "$a";mkdir "$a"
hub=$HOME/.cache/huggingface/hub
model=models--deepseek-ai--DeepSeek-V4.1-Flash-1214
snapshot=8108c1f477ea07125394e8be834696f6f9b13cfe
date -u +%FT%TZ > "$a/test-begin.txt"
(while true; do awk -v t="$(date -u +%s.%3N)" '/MemAvailable/{m=$2}/SwapTotal/{s=$2}/SwapFree/{print t,m,s-$2}' /proc/meminfo; sleep .50; done) > "$a/live.mem" & sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
docker run --rm --name "$engine-tests" --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --cpuset-cpus=0-4,10-14 --memory=40g --memory-swap=40g --pids-limit=4096 \
    -v "$dir/cache/r7-work:/c" -v "$hub/$model:$hub/$model:ro" -v "$hub/blobs:$hub/blobs:ro" -w /opt/spark-ds41f/candidate/spark_ds41 \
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

awk 'NR==1||$2<l {l=$2} END{print "GPU test minimum available GiB",l/1048576}' "$a/live.mem"
```

## Isolated TP1 smoke

The first dry plan (`trial-1`) was clean. The plan checker stopped
before startup because it expected a mounted source revision. An
installed image reports the matching package digest instead. Verified
the full image ID, package label and clean checkout, then checked
the installed code line on a second clean plan. Both had only dgx4,
no running engine and a new TP1 shape.

The [14 answers](tp1-smoke-r7.json) on `trial-2` matched the prompt
lengths, output lengths and text digest prefixes of the saved
reference and revision 6. The longest input was 138,574 tokens.
All error counters were zero, including partial slot returns. The
configuration used 5,903 slots and a 30-draft copy ceiling. Startup
and serving minima were 4.55 and 3.61 GiB. Maximum system swap
in use was 398.50 and 390.25 MiB respectively. The client
reported a minimum of 3.49 GiB.

The 21 input documents came from commit
`917ff6c7bd00e2726c737f31aed6adbd2b793660`. The isolated engine and
guard stopped, huge pages were released and only the disposable
KV files were removed. The smoke check covers TP1. It does not
measure the rate of the installed build or qualify other shapes.

```bash
a="$out/trial-2"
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

# Candidate 92 revision 8 verification

The base is revision 7 at `f262e81057d3f13709cab504e46db0332c7433a4`.
The candidate incorporates #1548 at `4ff38090aa3`, #1549 at `48c90f8bc65`
and #1550 at `d405d385072`. It also carries the replay, expert reader,
draft publication and prompt memory fixes and the two startup changes.
The [measurements](../../2026-12-31-prose-offload-92/README.md) and
[startup trials](../../2026-12-31-prose-offload-92/startup.md) describe the
controls, rejected variants and limits of the comparisons.

## First build

The [initial image](image-r8.json) used `340d3d36be7f492a204b39c861f659b0668a405c`.
The default doctor, 28 candidate profiles and TP1 smoke profile passed.
The pinned upstream patches applied cleanly in a fresh tree. Build check
and the 359-file release catalogue passed. The Linux suite ran 1,400
tests in 64.429 s with two hardware skips. Both passed in the image.
The focused suite gave 914 passes, two failures and one skip in 739.32 s.

The two failures in `test_expert_pool_optimizations.py` were
`test_short_single_pass_prefill_init_score_and_pump_dspark_window` and
`test_completed_guess_cannot_relabel_reused_slot[True]`. Both fixtures
create a pool with `object.__new__`, bypassing the constructor. The first
poll read a missing `_pending_nowait_live_rows` attribute. Both fixtures
now initialize it to zero like the constructor. All assertions remain.
The corrected build uses a different tag.

## Installed image

The [revision 8b image](image-r8b.json) used `79e3c165baa7f784ffd97330c4dd49aa3c05769c`.
Its package SHA-256 is `691e5f3c349b9efc0d86e3f3ee06867cd9eb7b72c445323d6d1e9969d45ffdf8`. The actual
runtime source tree is `51fcc24a0a86808c4ea5967282d31741bc38c387`,
identical to the [first image](image-r8.json) and TP1 trial `1c5f1ef0ea1`.
The package digest covers the tests too.

* All 30 doctor checks passed again. The pinned vLLM, TileLang and SparkNet
  patches applied from scratch. Build check passed in
  `.work/build/vllm-770a0d5eab90-68116861`. Catalogue verification found
  259 gate files, 100 exclusions and zero problems.
* Linux ran 1,400 tests in 65.962 s with two hardware skips. Both passed
  inside the new image. The installed Engram ABI 10 and expert ABI 15
  readers loaded from their prebuilt paths.
* The focused suite in the installed image passed 916 tests with one skip
  and 108 warnings in 310.95 s. Adaptive verification needs two CUDA
  devices in one host for the skipped test. Minimum available memory
  was 89.70 GiB. Both builds used the same scratch compilation cache,
  so the difference in test duration does not measure a speedup.
* The two offline comparison tests passed and the saved measurements
  reproduced the [aggregate](../../2026-12-31-prose-offload-92/results/final-summary.json)
  byte for byte.

## Installed TP1 smoke

The dry plan and the preflight on dgx4 both found a clean single-node
launch with no engine running. The installed package ran without a source
mount. We verified all 21 input documents against
`917ff6c7bd00e2726c737f31aed6adbd2b793660` before starting.

The [14 requests](tp1-smoke-r8.json) matched the recorded reference and
revision 7 on prompt lengths, output lengths and the first 12 hex digits
of each answer's SHA-256. The longest prompt contained 138,574 tokens.
The profile kept 5,903 slots and a copy limit of 30 drafts. The engine
log contained no monitored errors or partial slot returns. The test
stopped the isolated engine and removed its temporary KV files.

| Period | Samples | Minimum available GiB | Peak swap in use, MiB |
|---|---:|---:|---:|
| Startup | 299 | 5.82 | 449.31 |
| Serving | 1099 | 3.64 | 419.44 |

The client reported a minimum of 3.45 GiB. This checks output on one
Spark. It covers neither log probabilities nor performance qualification
of the installed image. The separate TP4 startup comparison used the
test revisions in the [startup record](../../2026-12-31-prose-offload-92/startup.md).
The promoted service and its profiles remain unchanged.

## Reproduction

Use an isolated checkout with the site's local maps and the existing
input documents as in [revision 7](verification-r7.md). Verify the
reservation, space, local paths and idle host first. Use a fresh tag for
each build. Inspect each plan, including live state and shape, before
applying it. Stop the test engine on failure too. Both GPU test runs
used local offline configuration fixtures under `$control/fixtures`.

| Fixture | SHA-256 |
|---|---|
| `facebook/opt-125m/config.json` | `54162c9cd0377110df1859dfabebb106fc0988c8aadb88207ce1ee0d34985df6` |
| `Qwen/Qwen3-0.6B/config.json` | `660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd` |

For the first build substitute the following values in the commands
below and stop after the focused tests. No engine was launched from
that build.

```bash
out="$root/r8"
engine=spark-ds41f-c92-r8
source_revision=340d3d36be7f492a204b39c861f659b0668a405c
image=spark-ds41f:exp-candidate-92-r8
pkg=c71c607b30349455214017ac45c0a47f8154197c8352068c61dce2bfd45735d5
```

The selected build used these commands, with a separate dry run of the
start plan in `trial-1` before the complete run in `trial-2`.

```bash
set -eu -o pipefail
root="$HOME/spark-lab/agents/candidate-92-r8"
dir="$root/spark-ds41f"
out="$root/r8b"
p=experiments/2026-12-29-candidate-92
profile="$p/smoke/tp1.json"
engine=spark-ds41f-c92-r8b
export PYTHONDONTWRITEBYTECODE=1
source_revision=79e3c165baa7f784ffd97330c4dd49aa3c05769c
image=spark-ds41f:exp-candidate-92-r8b
pkg=691e5f3c349b9efc0d86e3f3ee06867cd9eb7b72c445323d6d1e9969d45ffdf8
control="$HOME/spark-lab/agents/storage-92"
cd "$dir"
test ! -e "$out"
test -z "$(docker image ls -q "$image")"
git checkout -q --detach "$source_revision"
test -z "$(git status --porcelain)"
git diff --check f262e81057d HEAD
mkdir -p "$out" cache/smoke-kv cache/r8-work cache/host-tmp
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

# Read the image plan before applying it.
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
from spark_ds41.tilelang import prepare
from spark_ds41.model.saved_ends import SavedEnds
assert "TILELANG_SHARE_COMPILES" not in inspect.getsource(prepare.share_compiles)
assert hasattr(SavedEnds,"continues")
print("r8 paths present")
PY
docker run --rm --name c92-r8b-host-runtime --pull=never --network=none --gpus all --ipc host \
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
    -v "$control/fixtures/facebook:/opt/spark-ds41f/candidate/spark_ds41/facebook:ro" -v "$control/fixtures/Qwen:/opt/spark-ds41f/candidate/spark_ds41/Qwen:ro" \
    -v "$dir/cache/r8-work:/c" -v "$hub/$model:$hub/$model:ro" -v "$hub/blobs:$hub/blobs:ro" -w /opt/spark-ds41f/candidate/spark_ds41 \
    -e XDG_CACHE_HOME=/c/xdg -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/opt/spark-ds41f/candidate/spark_ds41:/opt/spark-ds41f/candidate/vllm \
    -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram-rows -e DIRECT_IO_TEST_DIR=/c/direct-io -e READER_TEST_DIR=/c \
    -e DS41F_SNAPSHOT="$hub/$model/snapshots/$snapshot" -e OMP_NUM_THREADS=8 \
    --entrypoint python3 "$image" -m pytest -q -rfs --tb=short -p no:cacheprovider --disable-warnings \
    tests/kernels/test_kernel_share.py tests/kernels/test_prepare_memory_awareness.py tests/kernels/moe/test_deepseek_v41_expert_slots.py::test_mapped_draft_slots_are_stable_until_synchronized_drain \
    tests/v1/core/test_{saved_ends,ced_prefix_restore,ced_prefix_window,ends_on_drive,kv_cache_ds41_seams,kv_offload_prefill_segments,kv_offload_poisoned_slots}.py \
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

# Read both cluster plans before applying them. Always stop, including on failure.
a="$out/trial-2"
mkdir "$a"
bin/spark --cluster-config "$profile" build check
bin/spark --cluster-config "$profile" doctor
bin/spark --cluster-config "$profile" cluster start --unqualified-shape
bin/spark --cluster-config "$profile" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$profile" doctor --live
( cd "$root/../candidate-92-r1/client" && timeout 1200 python3 -B "$dir/experiments/2026-12-28-memory-for-experts/client.py" http://127.0.0.1:8000 "$a/client.json" mid,long,longer )
python3 -B experiments/2026-12-28-one-spark-gains/same.py experiments/2026-12-28-one-spark-gains/results/stack/base-2/client.json "$a/client.json"
python3 -B - "$a/client.json" "$p/receipts/tp1-smoke-r7.json" <<'PY'
import json, sys
groups = json.load(open(sys.argv[1]))["groups"]
answers = [dict(group=g["name"], prompt=r["prompt"], out=r["out"], sha=r["sha"])
           for g in groups for r in g["requests"]]
assert len(answers) == 14 and answers == json.load(open(sys.argv[2]))["answers"]
PY
bin/spark --cluster-config "$profile" cluster stop --remove
bin/spark --cluster-config "$profile" cluster stop --remove --apply
```

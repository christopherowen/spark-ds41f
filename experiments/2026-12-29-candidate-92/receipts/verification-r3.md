# Candidate 92 revision 3

Source `e1ff9d85a095a53aa0808f5f491e40f50dfb46af`, based on r2 with the two
expert-slot ownership fixes at 6d71e51ce83 and the TP1 limit change
at e1ff9d85a09. The [image receipt](image-r3.json) identifies the
exact binary. The smoke used dgx4 with the same local KV isolation
and the same source of the client documents as
[revision 2](verification.md). The build used a clean detached
checkout at the stated source. No Python package was mounted
over the one installed in the image.

## Build and verification

* Default doctor plus all 28 profiles and the isolated profile passed.
  Fresh preparation built the lock's sources with the complete patch
  series. The build directory ended in 7139363e. Build check passed.
  The release coverage check found 355 files, including 255 selected
  for the gate and 100 excluded, with no problems.
* The host suite ran 1,400 cases. Both hardware skips passed in
  the image. Prebuilt Engram ABI 10 and expert ABI 14 loaded from the
  expected package paths. The foreground read entry point and both
  fixes were present.
* The 11 targeted test files passed 164 tests with 23 warnings in
  309.51 seconds, with a sampled minimum of 109.33 GiB available.
  The wider r2 GPU suite was not repeated for r3.
* The first dry run stopped before launch. The test driver expected
  the code line for a mounted source experiment. The packaged image
  reports a digest instead. Checking the exact packaged digest
  `e8e930070c1c` and checkout agreement fixed the driver. The
  start plan was repeated with an idle node and clean preflight.

The commands below assume an isolated dgx4 checkout and the node maps
described in the r2 verification. The hold and idle checks apply before
each operation. Read each plan and verify the image, shape and target
before applying it. The tag must be unused before building.

```bash
set -eu -o pipefail
root="$HOME/spark-lab/agents/candidate-92-r1"
dir="$root/spark-ds41f"
out="$root/r3"
p=experiments/2026-12-29-candidate-92
profile="$p/smoke/tp1.json"
engine=spark-ds41f-c92-r3
export PYTHONDONTWRITEBYTECODE=1
source_revision=e1ff9d85a095a53aa0808f5f491e40f50dfb46af
image=spark-ds41f:exp-candidate-92-r3
pkg=e8e930070c1c40e9f9a37bf6221127a5093eed3169660815488da1171aeb8cb0
cd "$dir"
git checkout -q --detach "$source_revision"
test -z "$(git status --porcelain)"
git diff --check 2ca30ce13f1 HEAD
mkdir -p "$out" cache/smoke-kv cache/r3-work cache/host-tmp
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
for name,mod,expected in [("engram",rows,10),("expert",pool,14)]:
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
print("both r3 paths present")
PY
docker run --rm --name c92-r3-host-runtime --pull=never --network=none --gpus all --ipc host \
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
    -v "$dir/cache/r3-work:/c" -v "$hub/$model:$hub/$model:ro" -v "$hub/blobs:$hub/blobs:ro" -w /opt/spark-ds41f/candidate/spark_ds41 \
    -e XDG_CACHE_HOME=/c/xdg -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/opt/spark-ds41f/candidate/spark_ds41:/opt/spark-ds41f/candidate/vllm \
    -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram-rows -e DIRECT_IO_TEST_DIR=/c/direct-io -e READER_TEST_DIR=/c \
    -e DS41F_SNAPSHOT="$hub/$model/snapshots/$snapshot" -e OMP_NUM_THREADS=8 \
    --entrypoint python3 "$image" -m pytest -q -rfs --tb=short -p no:cacheprovider --disable-warnings \
    tests/kernels/moe/test_expert_pool_fast_decode.py \
    tests/kernels/moe/test_expert_pool_optimizations.py tests/kernels/moe/test_expert_pool_moves.py \
    tests/kernels/moe/test_expert_pool_prefill_plan.py tests/kernels/moe/test_prompt_victims.py \
    tests/kernels/moe/test_copied_text.py tests/kernels/moe/test_expert_idle_reads.py \
    tests/kernels/moe/test_expert_first_fill.py tests/kernels/moe/test_expert_start_without_reading.py \
    tests/test_native_reader_failures.py tests/test_expert_guess.py 2>&1 | tee "$a/test.log" | tail -24
date -u +%FT%TZ > "$a/test-end.txt"
test -z "$(docker ps -q)"
```

## Isolated TP1 smoke

Both the start plan and removal plan identified only the isolated r3
container on dgx4. All 14 prompt lengths, output lengths and output
hash prefixes matched the pinned reference and r2 through 138,574
input tokens. None of the recorded engine error patterns or partial
slot returns occurred. The host sampler saw at least 4.61 GiB during
start and 3.44 GiB during requests. The client took samples at other
times and saw a lower minimum of 3.36 GiB. Both stayed above the
2.6 GiB floor. The engine and guard were stopped, huge pages released
and the disposable KV files removed.

The client ran from the saved 21 Markdown documents under the client
directory, checked against `917ff6c7bd00e2726c737f31aed6adbd2b793660`.
[The receipt](tp1-smoke-r3.json) identifies the client and reference.
The checks are about integration, output identity and available memory.
Multi-node qualification and promotion stay separate.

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

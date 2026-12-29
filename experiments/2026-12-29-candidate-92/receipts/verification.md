# Candidate 92 verification

The builds, host tests, GPU tests and isolated engine used dgx4.
No service was started or stopped elsewhere.
The first source was `e421ba29b5d0fec3928f55af5383cdf5adbbff23` from
`exp/2026-12-29-candidate-92-build`. Revision 2 uses
`7cb4bc77cc066cc72ee216ddfced18d67bc8d3df` from that branch, including the
[TP1 smoke profile](../smoke/tp1.json) added at `2badaeab1be`.
The profile changes the checkout path, container name and mount paths. It gives the
candidate an empty KV directory of its own while keeping the TP1 ring size,
image, model, graph, memory, scheduling and token settings. The existing
model files and kernel cache stay on the node. No package is mounted over
the installed software.

## Source and build

The private node maps remain on the host. The initial local three-node
checks failed because the default site map named four nodes. After selecting
the three-node map, four triangle checks still failed on an obsolete
`roce_gid_index` field. Removing that field in the scratch map fixed them.
The default and all 28 overlays passed. These checks cover configuration
and do not qualify hardware. Each host suite ran 1,400 tests with two skips
and no failures. Release coverage classified 355 files, 255 gated and 100
excluded, with no problems. The coverage check inspects the list of files.

Fresh preparation reproduced the lock without a tracked edit. The vLLM
tree is `ed2e8bab340f`, TileLang `77ea965158e0` and SparkNet `1a74aef1ff11`.
[The build receipt](image.json) records the exact image ID, time and memory.
The GPU import, TileLang import, SparkNet import and distributed-backend
smokes passed on both builds. Keep the [r1 image receipt](image-r1.json)
with the [original test results](gpu-r1.json).

The first image passed 2,627 tests, skipped five and failed the foreground
priority deadline. A diagnostic wrapped the gather builder and timed the
original test in separate processes with a shared, initially empty TileLang
cache. The first call took 1.654 s to prepare and 1.841 s in the test interval.
The repeat took 0.031 s to prepare and 0.032 s in the interval. The test
now prepares that kernel and both sets of IDs before it queues the reads.
A separate r2 run of this file started with a new TileLang cache. The
full r2 run used the same test cache as r1 and added the disk-backed
`PROGRAM_COPIES_TEST_DIR=/c` for the worker lifecycle test. Only the
priority test changed under `packages/`. The runtime sources are identical.

Commands below record this run. Check the coordinator and every node for
holds and requests before each operation. A start and stop each require
authorization and review of their plan.

```sh
root=$HOME/spark-lab/agents/candidate-92-r1
dir="$root/spark-ds41f"
cd "$dir"
p=experiments/2026-12-29-candidate-92
commit=e421ba29b5d0fec3928f55af5383cdf5adbbff23
image=spark-ds41f:exp-candidate-92-r1
git checkout --detach "$commit"
python3 scripts/example_site.py
bin/spark doctor
for f in "$p"/tp*.json; do bin/spark --cluster-config "$f" doctor; done
bin/spark --cluster-config "$p/tp1.json" build prepare --lock
bin/spark --cluster-config "$p/tp1.json" build check
python3 scripts/release_tests.py check .work/build/vllm-770a0d5eab90-82f1219d/src/vllm 770a0d5eab903ce8c34f7fd24334cb190dabae94 HEAD
python3 -m unittest discover -s tests -p 'test_*.py'
git diff --check a4c9f246de4 HEAD
bin/spark --cluster-config "$p/tp1.json" build image --apply
```

Revision 2 repeated the source checks after fetching the exact revision.
The second context was `.work/build/vllm-770a0d5eab90-a85905e4`.
The first was `.work/build/vllm-770a0d5eab90-82f1219d`.
Each release file check used just the corresponding prepared vLLM tree.

## In-image tests

Verified the prebuilt paths and ABI versions of both readers, Engram 10
and expert 14, and the expert reader's `read_until_mark` entry point.
The release runner used the normal deselections, all 22 changed package
test files, the full expert list, related regression tests and the four
vLLM middleware files. The free-memory assertions ran alone. See
[the file-level results](gpu.json) for the exact selection.

First run on r1

```bash
set -eu -o pipefail
cd "$dir"
test "$(git rev-parse HEAD)" = "$commit"
test -z "$(git status --porcelain)"
test -z "$(docker ps -q)"
test "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -gt 74
hub=$HOME/.cache/huggingface/hub
model=models--deepseek-ai--DeepSeek-V4.1-Flash-1214
snapshot=$(basename "$(ls -d "$hub/$model"/snapshots/* | head -1)")
out="$root/gpu"; mkdir "$out"; mkdir -p cache/unit-work
python3 - "$out/manifest.json" <<'PY'
from pathlib import Path
import subprocess,json,sys
config=json.load(open("config/release-tests.json"))
pkg="packages/spark_ds41/tests"
files=set(subprocess.check_output(["git","diff","--name-only","a4c9f246de4","HEAD","--",pkg],text=True).splitlines())
for pattern in """expert_pool_* kv_offload_prefill_segments adaptive_verification deepseek_v41_engram_rows
direct_loader_cuda gpu_sink prepare_kernels prompt_memory weight_transfer prefill_memory_decoupling
kv_cache_ds41_seams nvme_inflight_d2h dead_rows copy_drafts copy_drafts_scheduler deepseek_v41_tilelang_engram""".split():
    found=list(Path(pkg).rglob("test_"+pattern+".py"))
    assert found,pattern
    files.update(map(str,found))
pat="tests/entrypoints/unit_tests/serve/middleware/"
files.update(pat+"test_"+kind+"_middleware.py" for kind in ("authentication","cors","scaling","memory_back"))
print(len(files),"files",flush=True)
Path(sys.argv[1]).write_text(json.dumps({"files":sorted(files),"deselect":config["deselect"]}))
PY
python3 - "$out" <<'PY'
from pathlib import Path
import json,sys
out=Path(sys.argv[1])
m=json.loads((out/'manifest.json').read_text())
names=Path("experiments/2026-12-29-proven-for-candidate-91/experts.txt").read_text().splitlines()
files=set(m["files"])
files.update("packages/spark_ds41/"+x for x in names+["tests/test_cluster_features.py","tests/kernels/test_prepare_memory_awareness.py"])
assert all(Path(f).is_file() for f in files if f.startswith('packages/'))
alone="packages/spark_ds41/tests/test_prompt_memory.py"
files.remove(alone)
for name,fs in [('memory',[alone]),('changes',sorted(files))]:
    (out/name).mkdir()
    (out/name/'manifest.json').write_text(json.dumps({**m,"files":fs}))
    print(name,len(fs))
PY
docker run --rm -i --pull=never --network=none --gpus all --entrypoint python3 "$image" - <<'PY' | tee "$root/native.log"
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
PY
rc=0
for group in memory changes; do
    out="$root/gpu/$group"
    docker run --rm --name c92-r1-gate --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --cpuset-cpus=0-4,10-14 --memory=40g --memory-swap=40g --pids-limit=4096 \
    -v "$dir/scripts/release_tests:/b:ro" -v "$out:/out" -v "$dir/cache/unit-work:/c" -v /c/pytest-tmp-release \
    -v "$hub/$model:/hub/$model:ro" -w /opt/spark-ds41f/candidate/vllm \
    -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm \
    -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram-rows -e DIRECT_IO_TEST_DIR=/c/direct-io -e READER_TEST_DIR=/c \
    -e DS41F_SNAPSHOT="/hub/$model/snapshots/$snapshot" -e OMP_NUM_THREADS=8 \
    --entrypoint python3 "$image" /b/release_test_runner.py /out/manifest.json /out 2>&1 | tee "$out/log.txt" || rc=1
done
echo "$rc"
```

Revision 2 reused the selection from the first run. The separate
priority check is additional to the 58 files.

```bash
commit=7cb4bc77cc066cc72ee216ddfced18d67bc8d3df
image=spark-ds41f:exp-candidate-92-r2
cd "$dir"
git fetch --no-tags origin refs/heads/exp/2026-12-29-candidate-92-build
git checkout --detach "$commit"
git diff --exit-code e421ba29b5d HEAD -- packages/spark_ds41/spark_ds41 spark_ds41f scripts
bin/spark --cluster-config "$p/tp1.json" build prepare --lock
bin/spark --cluster-config "$p/tp1.json" build check
python3 scripts/release_tests.py check .work/build/vllm-770a0d5eab90-a85905e4/src/vllm 770a0d5eab903ce8c34f7fd24334cb190dabae94 HEAD
git diff --check a4c9f246de4 HEAD
bin/spark doctor
for f in "$p"/tp*.json "$p/smoke/tp1.json"; do bin/spark --cluster-config "$f" doctor; done
python3 -m unittest discover -s tests -p 'test_*.py' -v
bin/spark --cluster-config "$p/tp1.json" build image --apply
test "$(git rev-parse HEAD)" = "$commit"
test -z "$(git status --porcelain)"
test -z "$(docker ps -q)"
test "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -gt 74
hub=$HOME/.cache/huggingface/hub
model=models--deepseek-ai--DeepSeek-V4.1-Flash-1214
snapshot=$(basename "$(ls -d "$hub/$model"/snapshots/* | head -1)")
out="$root/r2/gpu"; mkdir "$out"
python3 - <<'PY'
import json
from pathlib import Path
src=Path("../gpu")
dst=Path("../r2/gpu")
for name in ["memory","changes","priority-cold"]:
    data=json.loads((src/("changes" if name=="priority-cold" else name)/"manifest.json").read_text())
    if name=="priority-cold":
        data["files"]=["packages/spark_ds41/tests/test_engram_publish_priority.py"]
    (dst/name).mkdir()
    (dst/name/"manifest.json").write_text(json.dumps(data))
PY
test ! -e "$dir/cache/unit-work/priority-cold-r2"
docker run --rm -i --pull=never --network=none --gpus all --entrypoint python3 "$image" - <<'PY' | tee "$root/r2/native.log"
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
PY
rc=0
for group in priority-cold memory changes; do
    kernel_cache=/c/tilelang
    if [[ "$group" == priority-cold ]]; then kernel_cache=/c/priority-cold-r2; fi
    echo "$group"
    out="$root/r2/gpu/$group"
    docker run --rm --name c92-r2-gate --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --cpuset-cpus=0-4,10-14 --memory=40g --memory-swap=40g --pids-limit=4096 \
    -v "$dir/scripts/release_tests:/b:ro" -v "$out:/out" -v "$dir/cache/unit-work:/c" -v /c/pytest-tmp-release \
    -v "$hub/$model:/hub/$model:ro" -w /opt/spark-ds41f/candidate/vllm \
    -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm \
    -e TILELANG_CACHE_DIR="$kernel_cache" -e PROGRAM_COPIES_TEST_DIR=/c -e ENGRAM_ROWS_TEST_DIR=/c/engram-rows -e DIRECT_IO_TEST_DIR=/c/direct-io -e READER_TEST_DIR=/c \
    -e DS41F_SNAPSHOT="/hub/$model/snapshots/$snapshot" -e OMP_NUM_THREADS=8 \
    --entrypoint python3 "$image" /b/release_test_runner.py /out/manifest.json /out 2>&1 | tee "$out/log.txt" || rc=1
done
test "$rc" = 0
```

## Results on r2

The 58 files passed 2,629 cases with zero failures and four skips, excluding
the additional pass from the standalone priority test. One case needs two
CUDA devices. The others cover an inapplicable layer boundary, a configuration
the model rejects, and a draft count below the available range. The image
ran the two host-suite skips separately with Torch and NumPy present.
Both passed, including the native CUDA and io_uring lifecycle.

```bash
mkdir -p "$dir/cache/host-tmp"
docker run --rm --name c92-host-runtime --pull=never --network=none --gpus all --ipc host \
    --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory=32g --memory-swap=32g \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TMPDIR=/scratch -e OMP_NUM_THREADS=8 \
    -v "$dir/tests:/host/tests:ro" -v "$dir/cache/host-tmp:/scratch" -w /host --entrypoint python3 "$image" \
    -m unittest -v tests.test_kv_nvme_offload.TestDS41NVMeKVOffload.test_native_cuda_uring_roundtrip_fault_and_lifecycle \
    tests.test_nvme_sparse_kv_levers.TestNVMeSparseKVLevers.test_model_state_cudagraph_case 2>&1 | tee "$root/r2/host-runtime.log"
```

## One TP1 start

Use the r2 commit in the same detached checkout after the
unit tests. Read the start and stop plans separately and confirm the only
node is the idle target. No replacement, shape change or cache erasure is
part of this test. The first 4 requests are the client's warmup. The other
10 cover short and long prompts with uncached prefixes. Compare all
14 ordered triples of prompt length, completion length and 12 hexadecimal
digits of the text SHA-256 against the [recorded outputs](../../2026-12-28-one-spark-gains/results/stack/base-2/client.json).
A partial set fails. Discard client timings for performance purposes.

```sh
mkdir -p "$root/client"
git archive 917ff6c7bd00e2726c737f31aed6adbd2b793660 docs | tar -xf - -C "$root/client"
test "$(git rev-parse HEAD)" = 7cb4bc77cc066cc72ee216ddfced18d67bc8d3df
smoke="$p/smoke/tp1.json"
mkdir -p cache/smoke-kv
bin/spark --cluster-config "$smoke" doctor
bin/spark --cluster-config "$smoke" build check
bin/spark --cluster-config "$smoke" cluster start --unqualified-shape
# After plan review and authorization
bin/spark --cluster-config "$smoke" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$smoke" doctor --live
( cd "$root/client" && timeout 620 python3 "$dir/experiments/2026-12-28-memory-for-experts/client.py" http://127.0.0.1:8000 "$root/client.json" mid,long,longer )
python3 experiments/2026-12-28-one-spark-gains/same.py experiments/2026-12-28-one-spark-gains/results/stack/base-2/client.json "$root/client.json"
docker logs --timestamps spark-ds41f-c92-r2 > "$root/engine.log" 2>&1
bin/spark --cluster-config "$smoke" cluster stop --remove
# After plan review and authorization
bin/spark --cluster-config "$smoke" cluster stop --remove --apply
```

### Observations on 29 December 2026

The start plan found no live engine. It named only dgx4, with TP1 and
1,048,576 tokens of context. The running image ID matched [the build](image.json).
The command started at 17:36:23 UTC and returned ready at 17:38:28.
The launcher reported API readiness at +114.9 s. Live doctor matched the
profile and recommended defragmenting the model shards. No shard was changed.

All [14 recorded triples](tp1-smoke.json) matched, including prompts
of 138,574 and 138,289 tokens. The pre-stop engine log contained no
error, traceback, CUDA failure or failed io_uring submission. Warnings
included an empty CUDA graph during capture, graph setting deprecations,
the experimental KV API, custom LoRA environment names and Torch threading.
The answer check did not exercise a LoRA request.

| UTC sampling period | Samples | Lowest MemAvailable | Highest system swap in use |
| --- | ---: | ---: | ---: |
| 17:36:23–17:38:28, startup | 490 | 3.41 GiB | 266,880 KiB |
| 17:38:49–17:43:41, live doctor and client | 1,148 | 3.59 GiB | 251,072 KiB |

The two sampling loops read `/proc/meminfo` about every 250 ms. Swap
was already at 177,152 KiB on the first sample. The interval between
the loops is unsampled. Both observed minima cleared the 2.6 GiB floor.
The stop plan matched only the smoke container and its memory guard.
Stop completed at 17:43:53 UTC. The container was gone, no other
container was running, and the default and all three huge-page pools
were zero. The temporary KV ring, test caches, prepared build directories
and superseded r1 image were removed. The r2 image and run records remain.
The node was left idle and the holds were released.

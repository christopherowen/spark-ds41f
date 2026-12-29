## Validation and run record

The test used the mounted package on the treatment commit with a private test cache. The unit test container exited before any serving plan. The four measured starts ran in the order `a-1`, `resume-1`, `resume-2`, `a-2`. Both control checkouts used `41eecc80909c5fec9b19666b1e2bfd900faf7c46`. Both treatments used `82ec871b3baf50762cf3df44604caa2f98d85b86`.

```bash
set -eu -o pipefail
root="$HOME/spark-lab/agents/edit-recovery-92"
dir="$root/spark-ds41f"
out="$root/runs"
p=experiments/2026-12-29-edit-recovery-92
profile="$p/tp1.json"
engine=spark-ds41f-edit-recovery-92
export PYTHONDONTWRITEBYTECODE=1
cd "$dir"
image=spark-ds41f:exp-candidate-92-r2
img=sha256:3c41a5b84a0aa38e394ff3f538b2e4d30f52f9bcac7b8dc86f4388a629553e32
r2=82ec871b3baf50762cf3df44604caa2f98d85b86
a="$out/resume-1"
test -z "$(docker ps -q)" && ! pgrep -x ds41-serve
test "$(docker image inspect -f '{{.Id}}' "$image")" = "$img"
test "$(git rev-parse HEAD)" = "$r2"
test -z "$(git status --porcelain)"
test "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -gt 74
mkdir -p "$a"
hub=$HOME/.cache/huggingface/hub
model=models--deepseek-ai--DeepSeek-V4.1-Flash-1214
snapshot=8108c1f477ea07125394e8be834696f6f9b13cfe
test -d "$hub/$model/snapshots/$snapshot"
mkdir -p cache/unit-work
date -u +%FT%TZ > "$a/test-begin.txt"
docker run --rm --name "$engine-tests" --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --cpuset-cpus=0-4,10-14 --memory=40g --memory-swap=40g --pids-limit=4096 \
    -v "$dir/packages/spark_ds41:/src:ro" -v "$dir/cache/unit-work:/c" -v "$hub/$model:/hub/$model:ro" -w /src \
    -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/src:/opt/spark-ds41f/candidate/vllm \
    -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram-rows -e DIRECT_IO_TEST_DIR=/c/direct-io -e READER_TEST_DIR=/c \
    -e DS41F_SNAPSHOT="/hub/$model/snapshots/$snapshot" -e OMP_NUM_THREADS=8 \
    --entrypoint python3 "$image" -m pytest -q -rs -p no:cacheprovider --disable-warnings \
    tests/v1/spec_decode/test_copy_drafts.py tests/v1/core/test_copy_drafts_scheduler.py \
    tests/v1/worker/test_dspark_greedy_markov.py tests/v1/core/test_runaway_guard.py \
    tests/kernels/moe/test_copied_text.py 2>&1 | tee "$a/test.log" | tail -24
date -u +%FT%TZ > "$a/test-end.txt"
```

For each start, the pinned Sonar client used `SPARK_DS41F_BENCH_STREAM_POLICY=recorded-1030`. We sampled available memory and swap from `/proc/meminfo` at 250 ms intervals, checked `nvidia-smi` and `sudo -n nvme smart-log /dev/nvme0 -o json` before and after the screen, and captured the full engine log before stopping. The per-request rates are the pinned client’s streamed rates. The model weights, fan settings and shared compiled kernel cache stayed in place.

## Validation and run record

The test used the mounted package on the treatment commit with a private test cache. The unit test container exited before any serving plan. The four measured starts ran in the order `a-1`, `wide-1`, `wide-2`, `a-2`. Both control checkouts used `21bf9ef61843f7eef85e73ea2172e3b457588412`. Both treatments used `a229e5a5011817d92f095cc2e105769e3fe6fa79`.

```bash
set -eu -o pipefail
root="$HOME/spark-lab/agents/prompt-read-92"
dir="$root/spark-ds41f"
out="$root/runs"
p=experiments/2026-12-29-prompt-read-92
profile="$p/tp1.json"
engine=spark-ds41f-prompt-read-92
export PYTHONDONTWRITEBYTECODE=1
cd "$dir"
image=spark-ds41f:exp-candidate-92-r2
img=sha256:3c41a5b84a0aa38e394ff3f538b2e4d30f52f9bcac7b8dc86f4388a629553e32
r2=a229e5a5011817d92f095cc2e105769e3fe6fa79
a="$out/wide-1"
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
    tests/kernels/moe/test_expert_pool_prefill_plan.py tests/kernels/moe/test_prompt_victims.py \
    tests/kernels/moe/test_expert_pool_optimizations.py tests/kernels/moe/test_deepseek_v41_expert_slots.py \
    tests/test_native_reader_failures.py 2>&1 | tee "$a/test.log" | tail -24
date -u +%FT%TZ > "$a/test-end.txt"
```

For each start, the pinned Sonar client used `SPARK_DS41F_BENCH_STREAM_POLICY=recorded-1030`. We sampled available memory and swap from `/proc/meminfo` at 250 ms intervals, checked `nvidia-smi` and `sudo -n nvme smart-log /dev/nvme0 -o json` before and after the screen, and captured the full engine log before stopping. The per-request rates are the pinned client’s streamed rates. The model weights, fan settings and shared compiled kernel cache stayed in place.

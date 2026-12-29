#!/usr/bin/env bash
# Unit tests of the expert slots with this checkout's package over the image's own. On a node that times nothing; no engine, no weights.
#   tests.sh OUTDIR [IMAGE]      IMAGE: r18 of candidate-91, else its r15 with the lock
set -uo pipefail
cd "$(dirname "$0")/../.."
out=$(realpath -m "$1"); mkdir -p "$out"; image=${2:-}; name=own-use-counts-unit
for i in spark-ds41f:exp-candidate-91-r18 spark-ds41f:exp-candidate-91-r15-locked; do [[ -n $image ]] || ! docker image inspect "$i" > /dev/null 2>&1 || image=$i; done
[[ -n $image ]] || { echo "no image"; exit 1; }
git status --porcelain | grep -q . && { echo "the checkout is not clean"; exit 1; }
package=$(docker run --rm --network none --entrypoint python3 "$image" -c "import spark_ds41; print(spark_ds41.__path__[0])"); mkdir -p "$out/cache"
echo "$image $package $(git rev-parse HEAD)" | tee "$out/what.txt"
timeout 1080 docker run --rm --name $name --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 60g --memory-swap 60g \
    -v "$PWD/packages/spark_ds41/spark_ds41:$package:ro" -v "$PWD/packages/spark_ds41/tests:/t/tests:ro" -v "$out/cache:/cache" -w /t \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e XDG_CACHE_HOME=/cache -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute -e OMP_NUM_THREADS=8 --entrypoint python3 \
    "$image" -m pytest -p no:cacheprovider -q -rs tests/kernels/moe/test_expert_pool_optimizations.py tests/kernels/moe/test_prompt_victims.py tests/kernels/moe/test_expert_pool_fast_decode.py tests/kernels/moe/test_expert_idle_reads.py tests/kernels/moe/test_expert_pool_moves.py tests/kernels/moe/test_expert_pool_prefill_plan.py tests/kernels/moe/test_missing_expert_arrival.py tests/kernels/moe/test_copied_text.py > "$out/unit.txt" 2>&1
code=$?; docker rm -f $name > /dev/null 2>&1; tail -15 "$out/unit.txt"; echo "exit $code"; exit $code

#!/usr/bin/env bash
# The unit tests of the expert slots on one node: run.sh DIRECTORY [COMMIT], from a clean checkout of the branch. About 4 minutes, containers side by side, no engine.
# With COMMIT the code and the tests are that commit's: run.sh DIRECTORY ae5f6e51511 is the base. Needs the r12 image. Results: DIRECTORY.
set -uo pipefail
IMAGE=spark-ds41f:exp-candidate-91-r12; out=$(mkdir -p "${1:?a directory for the results}" && cd "$1" && pwd); name=spark-ds41f-slots-$(basename "$out")
cd "$(dirname "$0")/../.." && repo=$PWD || exit 1
[[ -z $(docker ps -q --filter "name=$name") ]] || { echo "already running"; exit 1; }
tree=$out/tree; rm -rf "$tree"; mkdir -p "$tree"; git archive "${2:-HEAD}" packages/spark_ds41 scripts tests config spark_ds41f bin | tar -x -C "$tree" || exit 1
read -r -a model < <(python3 -c 'import sys; sys.path.insert(0, "scripts"); import release_tests as r; mounts, path = r.served_model(); print(path, *[f"{a}:{b}:ro" for a, b in mounts])')
mounts=(); for m in "${model[@]:1}"; do mounts+=(-v "${m/#\~/$HOME}"); done

gpu() {  # gpu NAME FILES...: files of packages/spark_ds41
    local n=$1; shift; mkdir -p "$out/$n"
    docker run --rm --name "$name-$n" --gpus all --network none --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory 24g \
        -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e DS41F_SNAPSHOT="${model[0]}" -e TILELANG_CACHE_DIR=/c/tilelang -e XDG_CACHE_HOME=/c \
        -v "$tree/scripts/release_tests:/b:ro" -v "$out/$n:/c" "${mounts[@]}" \
        -v "$tree/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$tree/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" \
        -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint timeout "$IMAGE" 1500 python3 -m pytest -q -rfEs --durations=3 -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models \
        --basetemp=/c/tmp "$@" > "$out/$n.txt" 2>&1
    echo "$? $n: $(tail -1 "$out/$n.txt")" >> "$out/all.txt"; sudo -n rm -rf "${out:?}/$n"
}

rm -f "$out/all.txt"
cd "$tree/packages/spark_ds41" || exit 1
slots=tests/kernels/moe/test_deepseek_v41_expert_slots.py
gpu slots $slots &
gpu moe $(ls tests/kernels/moe/test_*.py | grep -vx $slots) &
gpu pool $(ls tests/test_cluster_features.py tests/v1/worker/test_contiguous_cuda_pool.py tests/models/test_deepseek_v4_1_engram.py; grep -rlE "expert_slots|ExpertOffloadConfig|slot_memory" tests --include='test_*.py' | grep -v "^tests/kernels/moe/\|test_cluster_features\|test_contiguous_cuda_pool\|test_deepseek_v4_1_engram") &
# the recipe's tests need git and the locked SparkNet, which the image has not: they run on the host, for this checkout
[[ -n ${2:-} ]] || { (cd "$repo" && python3 -m unittest tests.test_recipe tests.test_undefined_globals) > "$out/recipe.txt" 2>&1; echo "$? recipe: $(tail -1 "$out/recipe.txt")" >> "$out/all.txt"; }
wait
rm -rf "$tree"; cat "$out/all.txt"
! grep -qv '^0 ' "$out/all.txt"

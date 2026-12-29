#!/usr/bin/env bash
# The tests of this change on one node: run.sh DIRECTORY, from a clean checkout of the branch. About 2 minutes, three containers side by side, no engine.
# Needs the r12 image. Results: DIRECTORY. The tests of the ends on the drive run where the branch has them.
set -uo pipefail
IMAGE=spark-ds41f:exp-candidate-91-r12; out=$(mkdir -p "${1:?a directory for the results}" && cd "$1" && pwd); name=spark-ds41f-two-phase-$(basename "$out")
cd "$(dirname "$0")/../.." && repo=$PWD || exit 1
[[ -z $(docker ps -q --filter "name=$name") ]] || { echo "already running"; exit 1; }
read -r -a model < <(python3 -c 'import sys; sys.path.insert(0, "scripts"); import release_tests as r; mounts, path = r.served_model(); print(path, *[f"{a}:{b}:ro" for a, b in mounts])')
mounts=(); for m in "${model[@]:1}"; do mounts+=(-v "${m/#\~/$HOME}"); done

gpu() {  # gpu NAME FILES...: tests of packages/spark_ds41 with this checkout's code
    local n=$1; shift; mkdir -p "$out/$n"
    docker run --rm --name "$name-$n" --gpus all --network none --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory 24g \
        -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e DS41F_SNAPSHOT="${model[0]}" -e TILELANG_CACHE_DIR=/c/tilelang -e XDG_CACHE_HOME=/c \
        -v "$repo/scripts/release_tests:/b:ro" -v "$out/$n:/c" "${mounts[@]}" \
        -v "$repo/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$repo/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" \
        -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint timeout "$IMAGE" 900 python3 -m pytest -q -rfE --durations=3 -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models \
        --basetemp=/c/tmp "$@" > "$out/$n.txt" 2>&1
    echo "$? $n: $(tail -1 "$out/$n.txt")" >> "$out/all.txt"; sudo -n rm -rf "${out:?}/$n"
}

rm -f "$out/all.txt"
core=tests/v1/core worker=tests/v1/worker
gpu drive $worker/test_nvme_inflight_d2h.py $worker/test_drive_save_imports.py $core/test_kv_offload_prefill_segments.py $core/test_ced_prefix_restore.py $core/test_sink_draft_zero.py \
    $(cd packages/spark_ds41 && ls $core/test_ends_on_drive.py $core/test_saved_ends.py $core/test_shared_window.py 2> /dev/null) &
gpu model tests/models/test_deepseek_v4_1_lora.py tests/models/test_deepseek_v4_1_attention.py &
docker run --rm --name "$name-repo" --network none --memory 8g --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -v "$repo:/r:ro" -w /r --entrypoint python3 "$IMAGE" \
    -m pytest -q -rfE -p no:cacheprovider tests/test_kv_nvme_offload.py tests/test_kv_saved_slots.py tests/test_nvme_sparse_kv_levers.py tests/test_recipe.py tests/test_undefined_globals.py > "$out/repo.txt" 2>&1
echo "$? repo: $(tail -1 "$out/repo.txt")" >> "$out/all.txt"
wait
cat "$out/all.txt"
! grep -qv '^0 ' "$out/all.txt"

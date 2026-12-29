#!/usr/bin/env bash
# The positions that the rows of a next turn attend to, without the repair and with it: windows.sh DIRECTORY [BEFORE AFTER], from a clean checkout. About 1 minute, no engine.
# windows.py lists them against the model's own code; test_deepseek_v41_ced_replay.py holds them. Both run with AFTER's tests on the code of each commit. Needs the r12 image.
set -uo pipefail
IMAGE=spark-ds41f:exp-candidate-91-r12; out=$(mkdir -p "${1:?a directory for the results}" && cd "$1" && pwd); before=${2:-ae5f6e51511} after=${3:-b6ea48ddfba}
here=$(cd "$(dirname "$0")" && pwd); cd "$here/../.." && repo=$PWD || exit 1
read -r -a model < <(python3 -c 'import sys; sys.path.insert(0, "scripts"); import release_tests as r; mounts, path = r.served_model(); print(path, *[f"{a}:{b}:ro" for a, b in mounts])')
mounts=(); for m in "${model[@]:1}"; do mounts+=(-v "${m/#\~/$HOME}"); done
arm() {  # arm NAME COMMIT
    local c=$out/tree-$1; rm -rf "$c"; mkdir -p "$c/c"
    git archive "$after:packages/spark_ds41" | tar -x -C "$c" && rm -r "$c/spark_ds41" && git archive "$2:packages/spark_ds41" spark_ds41 | tar -x -C "$c" || return 1
    docker run --rm --name "spark-ds41f-windows-$1" --gpus all --network none --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory 24g \
        -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/opt/spark-ds41f/candidate/spark_ds41:/b:/opt/spark-ds41f/candidate/vllm -e DS41F_SNAPSHOT="${model[0]}" -e TILELANG_CACHE_DIR=/c/tilelang \
        -v "$repo/scripts/release_tests:/b:ro" -v "$c/c:/c" "${mounts[@]}" -v "$here/windows.py:/windows.py:ro" \
        -v "$c/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$c:/opt/spark-ds41f/candidate/spark_ds41:ro" \
        -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint timeout "$IMAGE" 600 bash -c 'python3 /windows.py "$DS41F_SNAPSHOT" 2> /c/err || tail -5 /c/err
            python3 -m pytest -q -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models --basetemp=/c/tmp tests/kernels/attention/test_deepseek_v41_ced_replay.py 2>&1 | tail -40' > "$out/$1.txt" 2>&1
    sudo -n rm -rf "$c"
}
arm before "$before" & arm after "$after" & wait
for a in before after; do echo "== $a"; grep -v "^\(FAILED\|E \)" "$out/$a.txt" | grep "differ\|passed\|failed\|Error"; done

#!/usr/bin/env bash
# run.sh IMAGE OUT BEFORE AFTER READ_FILE: the cases of spin.py with the spark_ds41 of commit BEFORE and of AFTER, side by side, each in a process of its own. No GPU.
# Then the new test on both: it must fail on BEFORE and pass on AFTER. Before all that native.py, the native engine alone on the node, on the GPU, at most 100 s.
# Needs the clone this script is in to hold both commits. READ_FILE is a large file of the node, such as one of the checkpoint's. About seven minutes.
set -uo pipefail
image=$1 out=$2 before=$3 after=$4 file=$5; repo=$(cd "$(dirname "$0")/../.." && pwd); here=experiments/2026-12-28-drive-save-imports
mkdir -p "$out"
for arm in before after; do
    rm -rf "$out/$arm"; mkdir -p "$out/$arm"; git -C "$repo" archive "${!arm}:packages/spark_ds41" | tar -x -C "$out/$arm"
    git -C "$repo" show "$after:packages/spark_ds41/tests/v1/worker/test_drive_save_imports.py" > "$out/$arm/tests/v1/worker/test_drive_save_imports.py"
done
[[ -s $repo/$here/spin.py && -s $repo/$here/native.py ]] || { echo "this checkout has no spin.py or native.py"; exit 1; }
box() {  # box ARM NAME COMMAND...
    local arm=$1 name=$2; shift 2
    docker run --rm --name "spark-ds41f-save-$arm-$name" --network none --ulimit core=0 --memory 16g -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e TILELANG_CACHE_DIR=/tmp/tilelang \
        -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -v "$repo/scripts/release_tests:/b:ro" -v "$repo/$here/spin.py:/spin.py:ro" \
        -v "$out/$arm/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$out/$arm:/opt/spark-ds41f/candidate/spark_ds41:ro" -w /opt/spark-ds41f/candidate/spark_ds41 \
        --entrypoint "$1" "$image" "${@:2}" > "$out/$arm-$name.txt" 2>&1
    echo "exit $?" >> "$out/$arm-$name.txt"
}
mkdir -p "$out/ring"
docker run --rm --name spark-ds41f-save-native --gpus all --network none --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory 16g -e PYTHONDONTWRITEBYTECODE=1 \
    -e TILELANG_CACHE_DIR=/tmp/tilelang -e PYTHONPATH=/opt/spark-ds41f/candidate/vllm -v "$repo/$here/native.py:/native.py:ro" -v "$out/ring:/ring" -v "$file:/read.bin:ro" \
    -v "$out/before/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" --entrypoint python3 "$image" /native.py /ring/ring.bin /read.bin > "$out/native.txt" 2>&1
echo "exit $?" >> "$out/native.txt"; sudo -n rm -rf "$out/ring"
box before plain python3 /spin.py /tmp/ring.bin &
box before again python3 /spin.py /tmp/ring.bin &
box before short python3 /spin.py /tmp/ring.bin interval=0.0005 &
box before imported python3 /spin.py /tmp/ring.bin imported &
box before paused python3 /spin.py /tmp/ring.bin paused &
box after plain python3 /spin.py /tmp/ring.bin &
for arm in before after; do box $arm test python3 -m pytest -q -rfE -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models tests/v1/worker/test_drive_save_imports.py & done
wait
grep -hE "saved after|NOT DONE" "$out"/*.txt | sort > "$out/result.txt"; sed 's/^/native: /' "$out/native.txt" >> "$out/result.txt"; for arm in before after; do echo "$arm: $(tail -2 "$out/$arm-test.txt" | head -1)" >> "$out/result.txt"; done
echo "samples of all stacks while before-plain ran: $(grep -cE '^Timeout' "$out/before-plain.txt")" >> "$out/result.txt"
cat "$out/result.txt"; rm -rf "$out/before" "$out/after"; echo "RUN DONE"

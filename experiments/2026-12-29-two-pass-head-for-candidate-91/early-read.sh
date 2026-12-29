#!/usr/bin/env bash
# early-read.sh OUTDIR IMAGE   Does the compiled `vocab_input_norms` read the products before its wait? Compiles it as the head had it until 96e45aeb9f1
# (`before`) and as it is now (`now`), and lists the reads before the wait with the tool of 2026-12-28-early-constant-reads. Half a minute; no engine may
# run. The disassembler is the node's own (CUDA_TOOLS).
set -euo pipefail
out=$(realpath -m "$1") image=$2; cd "$(git rev-parse --show-toplevel)"; mkdir -p "$out"
[[ -z $(docker ps -q) ]] || { echo "a container runs"; exit 1; }
for arm in before:96e45aeb9f1~1 now:HEAD; do
    name=${arm%%:*}; mkdir -p "$out/$name/code" "$out/$name/cache"
    git archive "${arm#*:}" packages/spark_ds41 | tar -x -C "$out/$name/code"
    docker run --rm --name two-pass-head-early-read --gpus all --memory=16g --network none -e PYTHONDONTWRITEBYTECODE=1 -e TILELANG_CACHE_DIR=/c/cache -v "$out/$name:/c" \
        -v "${CUDA_TOOLS:-/usr/local/cuda-13.0}:/cuda:ro" -e NVDISASM=/cuda/bin/nvdisasm -e PYTHONPATH=/opt/spark-ds41f/candidate/vllm \
        -v "$out/$name/code/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/experiments/2026-12-28-early-constant-reads/tools:/t:ro" \
        --entrypoint bash "$image" -c 'python3 -c "from spark_ds41.tilelang import vocab_halves as h; h.input_norms(5120)" > /c/compile.txt 2>&1 || { tail -5 /c/compile.txt; exit 1; }
            python3 /t/early_reads.py /c/cache /c/reads.json 4 vocab_input_norms'
    echo "== $name"
    python3 - "$out/$name/reads.json" <<'P'
import json, sys
for row in json.load(open(sys.argv[1])):
    for name, k in row["kernels"].items():
        print(f"{name}: wait at {k['waits']}; before it {k['early']}; constant reads of {k['constant']}, before the wait already in PTX {k['constant_early_in_ptx']}")
    print(row.get("error", ""))
P
done

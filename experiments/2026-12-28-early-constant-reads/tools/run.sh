#!/usr/bin/env bash
# run.sh early OUTDIR [NAME_PATTERN]     reads before the wait in the machine code of the node's TileLang cache (CACHE=...)
# run.sh probe OUTDIR [ROUNDS]           constant reads after the wait, probe.cu
# run.sh heads OUTDIR                    byte comparison and paired timing of settings.json on the head and drafter chains (COMPARE_ONLY=1: no timing)
# run.sh scorers OUTDIR                  the same for the index scorer
# run.sh pairs OUTDIR TEST...            the same on the launches of kernel tests
# run.sh test OUTDIR TEST...             kernel tests with the launch-order check, own cache
# run.sh launches OUTDIR TEST...         which buffers written just before are read ahead of the wait: launches of kernel tests, machine code of their cache
# On a node held for it, whose own CUDA has the disassembler that the image lacks (CUDA_TOOLS). The image is candidate-91 r7 (r6 with IMAGE=) with this checkout's package mounted. pairs.py and scorers.py come from exp/2026-12-28-compiler-pragmas.
set -uo pipefail
mode=$1 out=$(realpath -m "$2"); shift 2
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-early-constant-reads image=${IMAGE:-spark-ds41f:exp-candidate-91-r7} earlier=77e4e1ee75d
work=$HOME/early-constant-reads; mkdir -p "$out" "$work/tilelang" "$work/earlier"
for f in pairs.py scorers.py; do git show "$earlier:experiments/2026-12-28-compiler-pragmas/tools/$f" > "$work/earlier/$f" || exit 1; done
box=(docker run --rm --name "early-reads-$mode" --gpus all --network none --ipc host --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 100g
    -v "$PWD:/w:ro" -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/$here:/h:ro" -v "$work/earlier:/e:ro" -v "$out:/out"
    -v "${CUDA_TOOLS:-/usr/local/cuda-13.0}:/cuda:ro" -e NVDISASM=/cuda/bin/nvdisasm -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -w /w/packages/spark_ds41 -e PYTHONPATH=/h/tools:/e:/opt/spark-ds41f/candidate/vllm)
timing=(-v "$work/tilelang:/c" -e TILELANG_CACHE_DIR=/c -e PAIRS_SETTINGS=/h/settings.json -e PAIRS_OUT=/out -e PAIRS_SHAPES="${PAIRS_SHAPES:-28}"
    -e PAIRS_TIME="$([[ -n ${COMPARE_ONLY:-} ]] && echo 0 || echo 1)" -e HEADS_COLUMNS="${HEADS_COLUMNS:-32320,129280}" -e HEADS_PARTS="${HEADS_PARTS:-greedy,sampled,drafter,screened}")
case $mode in
early) "${box[@]}" -v "${CACHE:-$HOME/projects/spark-ds41f/cache/spark-ds41f/jit/tilelang}:/c:ro" --entrypoint python3 "$image" /h/tools/early_reads.py /c /out/early.json 14 "$@";;
probe) "${box[@]}" --entrypoint bash "$image" -c 'cd /tmp; o="-O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a"; nvcc $o /h/tools/probe.cu -o probe && nvcc -cubin $o /h/tools/probe.cu -o probe.cubin && $NVDISASM -c probe.cubin > /out/probe.sass; ./probe "$@"' _ "$@";;
heads) "${box[@]}" "${timing[@]}" --entrypoint python3 "$image" -m heads;;
scorers) "${box[@]}" "${timing[@]}" --entrypoint python3 "$image" -c 'import plain, scorers';;
pairs) "${box[@]}" "${timing[@]}" --entrypoint python3 "$image" -m pytest -q --maxfail=20 -p plain -p no:cacheprovider "$@";;
test) "${box[@]}" -v "$work/tilelang:/c" -e TILELANG_CACHE_DIR=/c --entrypoint python3 "$image" -m pytest -q -p tests.kernels.deepseek_v41_pdl_sources -p no:cacheprovider "$@";;
launches) "${box[@]}" "${timing[@]}" --entrypoint bash "$image" -c 'python3 -m early_writers launches /out/launches.json "$@"; python3 /h/tools/early_reads.py /c /out/early.json 14 > /out/early.txt; python3 -m early_writers join /out/launches.json /out/early.json /c' _ "$@";;
esac 2>&1 | tee "$out/$mode.log" | tail -"${LINES_SHOWN:-60}"

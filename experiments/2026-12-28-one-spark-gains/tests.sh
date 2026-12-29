#!/usr/bin/env bash
# The unit tests of a package in the image, one container a file, five at a time: tests.sh OUTDIR PACKAGE BASE FILE...
# Files that fail are run again alone. What still fails is run with BASE's package and tests; a test that fails there too is not
# counted. Exit 1 if a test fails only with PACKAGE. One line a file in OUTDIR/tests.txt. On a shared node: JOBS=1 MEMORY=14g CPUS=0-4.
set -uo pipefail
out=$1 package=$2 base=$3; shift 3
repo=$(git rev-parse --show-toplevel); work=~/one-spark-gains; mkdir -p "$out" $work/jit
export repo work out IMAGE
unpack() { rm -rf "$work/tests/$1"; mkdir -p "$work/tests/$1"; git -C "$repo" archive "$2" packages/spark_ds41 | tar -x -C "$work/tests/$1"; }
unpack set "$package" && unpack base "$base" || exit 2
one() {  # one TREE FILE LOG
    local tree=$work/tests/$1/packages/spark_ds41 vllm=()
    # The tokenizer's tests run with the patched vLLM files.
    [[ $2 == tests/tokenizers_/* && $1 == set ]] && for f in hf deepseek_v41; do vllm+=(-v "$work/vllm-patched/vllm/tokenizers/$f.py:/opt/spark-ds41f/candidate/vllm/vllm/tokenizers/$f.py:ro"); done
    until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 40 * 1048576 )); do sleep 2; done
    docker run --rm --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
        --label one-spark-gains=test --memory "${MEMORY:-60g}" --memory-swap "${MEMORY:-60g}" --cpuset-cpus "${CPUS:-0-19}" -v "$tree/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
        -v "$tree/spark_ds41:/t/spark_ds41:ro" -v "$tree/tests:/t/tests:ro" -v "$work/jit:/cache" -v "$HOME/.cache/huggingface/hub:/hub:ro" "${vllm[@]}" -w /t \
        -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute \
        -e XDG_CACHE_HOME=/cache/xdg -e OMP_NUM_THREADS=4 --entrypoint timeout "$IMAGE" 1500 python3 -m pytest -p no:cacheprovider -q -rfE "$2" > "$3" 2>&1
    local code=$?
    [[ $code == 5 ]] && code=0  # no test in the file
    echo "$code $2 $(date -u +%T) $(grep -E '(passed|failed|error|skipped).* in ' "$3" | tail -1 | tr -d '=')" >> "$out/tests.txt"
    return $code
}
export -f one
failed() { grep -hoE '^(FAILED|ERROR) [^ ]+' "$1" | awk '{print $2}' | sort -u; }
: > "$out/tests.txt"
printf '%s\n' "$@" | xargs -P "${JOBS:-5}" -I{} bash -c 'f={}; one set "$f" "$out/$(echo "${f%.py}" | tr / .).txt" || true'
bad=0
for file in $(awk '$1 != 0 {print $2}' "$out/tests.txt"); do
    log=$out/$(echo "${file%.py}" | tr / .)
    one set "$file" "$log-alone.txt" && continue
    base_code=0
    [[ -f $work/tests/base/packages/spark_ds41/$file ]] && { one base "$file" "$log-base.txt" || base_code=1; }
    only=$(comm -23 <(failed "$log-alone.txt") <(failed "$log-base.txt" 2> /dev/null))
    # A run that ended without naming a failed test (a crash, the time limit) counts unless the base's does too.
    [[ -z $(failed "$log-alone.txt") && $base_code == 0 ]] && only="$file ended without a result"
    if [[ $only ]]; then bad=1; echo "FAILS ONLY WITH THE SET: $only" | tee -a "$out/tests.txt"; else echo "fails in the base too: $file" | tee -a "$out/tests.txt"; fi
done
awk '$1 == 0 && match($0, /[0-9]+ passed/) { p += substr($0, RSTART, RLENGTH) } $1 == 0 && match($0, /[0-9]+ skipped/) { s += substr($0, RSTART, RLENGTH) }
     END { print p + 0 " passed, " s + 0 " skipped in the files without a failure" }' "$out/tests.txt" | tee -a "$out/tests.txt"
exit $bad

#!/usr/bin/env bash
# run.sh survey OUTDIR [NAME_PATTERN]            every kernel family of the node's TileLang cache under each compiler setting
# run.sh compare|time OUTDIR SETTINGS.json TEST...  kernel tests with the named kernels built with each setting (compare: no timing)
# run.sh scorers|drafter_head|context_front OUTDIR SETTINGS.json  timing of kernels that no test launches at the shapes we serve
# On a node held for it. The image is candidate-91 r7 with this checkout's package mounted.
set -uo pipefail
mode=$1 out=$(realpath -m "$2"); shift 2
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-compiler-pragmas image=${IMAGE:-spark-ds41f:exp-candidate-91-r7}
work=$HOME/compiler-pragmas; mkdir -p "$out" "$work/tilelang"
box=(docker run --rm --name "pragmas-$mode" --gpus all --network none --ipc host --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 100g
    -v "$PWD:/w:ro" -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/$here/tools:/b:ro" -v "$out:/out"
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 --entrypoint python3)
case $mode in
survey)
    "${box[@]}" -v "${CACHE:-$HOME/projects/spark-ds41f/cache/spark-ds41f/jit/tilelang}:/c:ro" "$image" /b/survey.py /c /out/survey.json 14 "$@" 2>&1 | tee "$out/survey.log";;
compare|time|scorers|drafter_head|context_front)
    settings=$1; shift
    command=(-m pytest -q --maxfail=20 -p pairs -p no:cacheprovider "$@"); [[ $mode == compare || $mode == time ]] || command=(-m "$mode")
    "${box[@]}" -w /w/packages/spark_ds41 -v "$work/tilelang:/c" -v "$(realpath "$settings"):/settings.json:ro" \
        -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e TILELANG_CACHE_DIR=/c -e PAIRS_SETTINGS=/settings.json -e PAIRS_OUT=/out \
        -e PAIRS_SHAPES="${PAIRS_SHAPES:-8}" -e PAIRS_TIME="$([[ $mode == compare ]] && echo 0 || echo 1)" "$image" "${command[@]}" 2>&1 | tee "$out/$mode.log" | tail -3;;
esac

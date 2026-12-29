#!/usr/bin/env bash
# units2.sh OUTDIR GITDIR CPUS NAME=COMMIT:FILES...   Unit tests in the r12 image with that commit's package, one container for each NAME, all at once.
set -uo pipefail
out=$(realpath -m "$1") git=$2 cpus=$3 image=spark-ds41f:exp-candidate-91-r12; shift 3
[[ ! -e $out ]] || { echo "$out is there"; exit 1; }; mkdir -p "$out"
trap 'docker rm -f $(docker ps -q --filter name=^one-spark-unit-) > /dev/null 2>&1; exit 1' TERM INT HUP
part() {
  local name=$1 commit=$2; shift 2; local t="$out/$name" w="$out/$name-work"; mkdir -p "$t" "$w"
  git -C "$git" archive "$commit" | tar -x -C "$t" || return 1
  read -r -a model < <(cd "$t" && python3 - <<'P'
import sys; sys.path.insert(0, "scripts"); import release_tests as r
m, p = r.served_model(); print(p, *[f"{a}:{b}:ro" for a, b in m])
P
)
  local snap=${model[0]} mounts=(); for m in "${model[@]:1}"; do mounts+=(-v "${m/#\~/$HOME}"); done
  timeout 900 docker run --rm --name "one-spark-unit-$name" --gpus all --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --cpuset-cpus "$cpus" --memory=24g --network none \
    -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram -e DIRECT_IO_TEST_DIR=/c/direct -e READER_TEST_DIR=/c -e DS41F_SNAPSHOT="$snap" \
    -v "$t/scripts/release_tests:/b:ro" -v "$w:/c" "${mounts[@]}" -v "$t:/repo:ro" \
    -v "$t/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$t/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" \
    -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint bash "$image" -c "${BEFORE:-true}; exec python3 -m pytest -q -rfE -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models --continue-on-collection-errors --basetemp=/c/tmp $*" > "$out/$name.txt" 2>&1
  echo "$(date -u +%T) $name $commit exit $? $(tail -1 "$out/$name.txt")" | tee -a "$out/summary.txt"
}
for a in "$@"; do name=${a%%=*} rest=${a#*=}; part "$name" "${rest%%:*}" ${rest#*:} & done; wait
sudo -n rm -rf "$out"/*-work; for a in "$@"; do rm -rf "$out/${a%%=*}"; done
echo "UNITS DONE $(date -u +%T)" | tee -a "$out/summary.txt"

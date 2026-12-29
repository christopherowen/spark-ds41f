#!/usr/bin/env bash
# arrive.sh PREPARED OUT [LAYER...]: packs LAYERs of the folder PREPARED (as links in OUT, the folder itself stays as it is) and times arrive.py on them: plain, always packed, and packed from 3 missing experts on.
# CPUS, MEMORY: limits of the container.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(git -C "$here" rev-parse --show-toplevel); prepared=$(realpath "$1") out=$(realpath -m "$2"); shift 2; layers=("$@"); ((${#layers[@]})) || layers=(20)
mkdir -p "$out/plain" "$out/packed" "$out/cache"
for l in "${layers[@]}"; do for d in plain packed; do ln -sf "$prepared/layer_0$l.bin" "$out/$d/"; done; done
run() { docker run --rm --name packed-arrive --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
    --cpuset-cpus="${CPUS:-0-19}" --memory="${MEMORY:-24g}" -v "$repo/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$out:/o" -v "$here:/e:ro" -v "$prepared:$prepared:ro" \
    -e PYTHONDONTWRITEBYTECODE=1 -e XDG_CACHE_HOME=/o/cache -e TILELANG_CACHE_DIR=/o/cache/tilelang -e CUDA_DEVICE_MAX_CONNECTIONS=32 -e AHEAD -e ROWS -e TURNS -e MOST -e MISSING -w /o --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" "$@"; }
[[ -e $out/packed/layer_0${layers[0]}.bin.packed ]] || run -m spark_ds41.expert_slots.packed /o/packed
[[ -n ${PACK_ONLY:-} ]] || run /e/arrive.py "/o/plain/layer_0${layers[0]}.bin" "/o/packed/layer_0${layers[0]}.bin@1" "/o/packed/layer_0${layers[0]}.bin@3"

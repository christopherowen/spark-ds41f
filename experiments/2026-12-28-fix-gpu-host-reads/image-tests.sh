#!/usr/bin/env bash
# image-tests.sh IMAGE OLD_IMAGE SPARKNET_TREE CHECKOUT OUT: the locked host memory as an image has it installed.
# SPARKNET_TREE is the prepared tree that the image was built from, CHECKOUT this repository at the image's commit. CORES limits the cores.
set -uo pipefail
image=$1 old=$2 tree=$3 checkout=$4 out=$5; mkdir -p "$out"
run() { # name, image, gpu or cpu, command
    local gpu=(); [ "$3" = gpu ] && gpu=(--gpus all)
    docker run --rm --name "locked-image-$1" "${gpu[@]}" --network none --cpuset-cpus "${CORES:-0-19}" --memory=24g --memory-swap=24g \
        --ulimit=memlock=-1:-1 --cap-add=IPC_LOCK -v "$tree:/tree:ro" -v "$checkout:/checkout:ro" -e PYTHONDONTWRITEBYTECODE=1 -w /tmp \
        --entrypoint bash "$2" -c "$4" > "$out/$1.txt" 2>&1
    echo "$1: exit $?, $(grep -E '^(Ran|OK|FAILED|[0-9]+ (passed|failed)|same|exchange)' "$out/$1.txt" | tail -3 | tr '\n' ' ')"
}
at='$(python3 -c "import importlib.util as u, sys; print(u.find_spec(sys.argv[1]).submodule_search_locations[0])" '
# SparkNet's tests look for its sources beside them, so the installed module takes the place of the tree's.
tests="cp -r /tree /tmp/s && rm -r /tmp/s/sparknet && cp -r ${at}sparknet) /tmp/s/sparknet && cd /tmp/s && export PYTHONPATH=/tmp/s"
two="for f in test_host_memory.py test_direct_mesh.py; do python3 -m unittest discover -v -s tests -p \$f || failed=1; done; exit \${failed:-0}"
want() { [[ " ${PARTS:-$1} " == *" $1 "* ]]; }
want same && run same "$image" cpu "diff -r -x __pycache__ -x _include -x README.md /tree/sparknet ${at}sparknet) && diff -r -x __pycache__ -x '*.so' /checkout/packages/spark_ds41/spark_ds41 ${at}spark_ds41) && echo same files as the sources"
want region && run region "$image" gpu "python3 /checkout/experiments/2026-12-28-fix-gpu-host-reads/region.py"
want region-old && run region-old "$old" gpu "python3 /checkout/experiments/2026-12-28-fix-gpu-host-reads/region.py"
want memory && run memory "$image" gpu "$tests && $two"
want memory-old && run memory-old "$old" cpu "$tests && $two"
want package && run package "$image" gpu "cp -r /checkout/packages/spark_ds41/tests /tmp/t && cd /tmp/t && python3 -m pytest -q -p no:cacheprovider test_host_memory_for_kernels.py test_prompt_memory.py"
want cpu && run cpu "$image" cpu "$tests && python3 -m unittest discover -s tests -p 'test_*.py'"

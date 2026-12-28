#!/bin/bash
# SparkNet's CPU tests on two trees, then the locked memory on the GPU:
# tests.sh IMAGE BASE_TREE NEW_TREE PACKAGE_CHECKOUT OUT
# PARTS="cpu-base cpu-new locked package speed": only these; `speed` needs the node to itself
set -u
image=$1 base=$2 new=$3 checkout=$4 out=$5
mkdir -p "$out"
run() {
  name=$1 tree=$2; shift 2
  [[ " ${PARTS:-$name} " == *" $name "* ]] || return
  docker run --rm --name "fix-gpu-host-reads-$name" --gpus all --network=none \
    --memory=24g --memory-swap=24g --ulimit=memlock=-1:-1 --cap-add=IPC_LOCK \
    -v "$tree:/sparknet:ro" -v "$checkout:/checkout:ro" -e PYTHONPATH=/sparknet \
    -v "$checkout/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -e PYTHONDONTWRITEBYTECODE=1 -w /tmp --entrypoint bash "$image" -c "$*" >"$out/$name.txt" 2>&1
  echo "$name: exit $?, $(grep -E '^(Ran|OK|FAILED|[0-9]+ passed|=+ .*(passed|failed))' "$out/$name.txt" | tail -2 | tr '\n' ' ')"
}
cpu='cp -r /sparknet /tmp/s && cd /tmp/s && export PYTHONPATH=/tmp/s && python3 -m unittest discover -s tests -p "test_*.py"'
run cpu-base "$base" "$cpu"
run cpu-new "$new" "$cpu"
run locked "$new" 'cd /sparknet && for f in test_host_memory.py test_direct_mesh.py; do python3 -m unittest discover -v -s tests -p $f || failed=1; done; exit ${failed:-0}'
run package "$new" 'cp -r /checkout/packages/spark_ds41/tests/test_host_memory_for_kernels.py /tmp && python3 -m pytest -q -p no:cacheprovider /tmp/test_host_memory_for_kernels.py'
run speed "$new" 'python3 /sparknet/tests/gpu/test_host_memory_speed.py'

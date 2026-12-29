#!/usr/bin/env bash
# last-checks.sh TREE: the simulation's checks from the idle relays to the end, on the fast cores and CPU 0, which `placement` needs
S=$(realpath "$1"); F=$(mktemp -d); trap 'rm -rf $F' EXIT
sed -e 's/^int main(void) {/int main(void) { mesh_idle_relay_cpu_test(1); mesh_idle_relay_cpu_test(0); mesh_worker_failure_test(); mesh_alltoallv_test(0); mesh_alltoallv_test(1); mesh_alltoallv_test(3); placement(); gid_selection(); printf("last checks passed\\n"); return 0; }\n__attribute__((unused)) static int whole_main(void) {/' \
    "$S/tests/oneshot_sim/simulate.c" > "$F/last.c"
docker run --rm --name fix-gpu-host-reads-last --cpuset-cpus 0,5-9,15-19 --network none -v "$S:/s:ro" -v "$F/last.c:/last.c:ro" --entrypoint bash spark-ds41f:exp-candidate-91-r12 -c '
    cc -O1 -g -std=gnu11 -w -fsanitize=address,undefined -pthread -I/s/include -I/s/tests/oneshot_sim -I/s/sparknet/oneshot /last.c /s/sparknet/oneshot/_roce_config.c -o /tmp/last && timeout 100 /tmp/last; echo "exit $?"'

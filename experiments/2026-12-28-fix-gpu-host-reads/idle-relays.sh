#!/usr/bin/env bash
# idle-relays.sh: SparkNet's test of the idle relays' CPU time, alone, 20 times on slow cores, on fast ones and on any; needs a tree at ~/fix-gpu-host-reads/base
S=~/fix-gpu-host-reads/base; B=$(mktemp -d); trap 'rm -rf $B' EXIT
sed -e 's/^int main(void) {/int main(int argc, char **argv) { (void)argc; (void)argv; for (int k = 0; k < 10; k++) { mesh_idle_relay_cpu_test(1); mesh_idle_relay_cpu_test(0); } return 0; }\n__attribute__((unused)) static int whole_main(void) {/' \
    -e 's/    assert(used <= max_cpu_s);/    printf("host wake %d: %.4f s\\n", host_wake, used); fflush(stdout);/' -e 's/if (used > max_cpu_s) {/if (0) {/' $S/tests/oneshot_sim/simulate.c > $S/../simulate-idle.c
for cores in 0-4,10-14 5-9,15-19 0-19; do echo "== cores $cores"
    docker run --rm --name fix-gpu-host-reads-idle --cpuset-cpus $cores --network none -v $S:/s:ro -v $S/../simulate-idle.c:/simulate-idle.c:ro --entrypoint bash spark-ds41f:exp-candidate-91-r12 -c '
        cc -O1 -g -std=gnu11 -w -fsanitize=address,undefined -pthread -I/s/include -I/s/tests/oneshot_sim -I/s/sparknet/oneshot /simulate-idle.c /s/sparknet/oneshot/_roce_config.c -o /tmp/idle && /tmp/idle'
done

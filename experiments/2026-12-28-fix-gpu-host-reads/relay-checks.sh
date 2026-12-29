#!/usr/bin/env bash
# relay-checks.sh TREE [IMAGE]: the repaired check of idle relays in SparkNet's simulation. TREE is a prepared SparkNet tree with 0017.
# 1. The check alone, 20 times on slow cores, on fast ones and on any. 2. Two broken relays, which it has to refuse. 3. The whole simulation on
# slow cores, on fast ones and on any. CPU 0 is in every set of part 3, because the check of the thread placement needs it.
# FAST and ANY name other cores where some are taken.
set -euo pipefail
S=$(realpath "$1"); IMAGE=${2:-spark-ds41f:exp-candidate-91-r12}; FAST=${FAST:-5-9,15-19}; ANY=${ANY:-0-19}; T=$(mktemp -d); trap 'rm -rf $T' EXIT
cp -r "$S/include" "$S/sparknet" "$S/tests" "$T/"
cat > "$T/only.py" <<'P'
import sys
sim, proxy = "/t/tests/oneshot_sim/simulate.c", "/t/sparknet/oneshot/_roce_proxy.c"
t = open(sim).read()
def one(text, a, b, n=1):
    assert text.count(a) == n, (a, text.count(a)); return text.replace(a, b)
t = one(t, "int main(void) {", """int main(void) {
    for (int k = 0; k < ROUNDS; k++) { mesh_idle_relay_checks_test(1); mesh_idle_relay_checks_test(0); }
    return 0;
}
__attribute__((unused)) static int whole_main(void) {""")
t = one(t, "        assert(checks > 0u && checks <= most);", '        printf("wake %d relay %d: %llu of %llu\\n", host_wake, r, (unsigned long long)checks, (unsigned long long)most); fflush(stdout);\n'
        "        assert(checks > 0u && checks <= most);")
open("/tmp/only.c", "w").write(t.replace("../../sparknet/oneshot/_roce_proxy.c", "/tmp/proxy.c"))
p = open(proxy).read()
if sys.argv[1] == "spins":     # a wait that timed out starts the idle spin again, as before patch 0007's repair
    p = one(p, "idle_iters = 63u;", "idle_iters = 0u; idle_since_ns = idle_now_ns();")
if sys.argv[1] == "untimed":   # a wait without an end, so a late rank's data is never seen
    a = "futex_wait_private(&m->relay_parked, 1u, &ts);"
    assert p.count(a) == 2; i = p.rindex(a); p = p[:i] + "(void)ts; futex_wait_private(&m->relay_parked, 1u, NULL);" + p[i + len(a):]
open("/tmp/proxy.c", "w").write(p)
P
run() { # cores, kind, rounds
    docker run --rm --name "fix-gpu-host-reads-relays-$$" --cpuset-cpus "$1" --network none -v "$T:/t:ro" --entrypoint bash "$IMAGE" -c "
        python3 /t/only.py $2 && cc -O1 -g -std=gnu11 -w -DROUNDS=$3 -fsanitize=address,undefined -pthread -I/t/include -I/t/tests/oneshot_sim -I/t/sparknet/oneshot \
            /tmp/only.c /t/sparknet/oneshot/_roce_config.c -o /tmp/only && /tmp/only" 2>&1
}
for cores in 0-4,10-14 $FAST $ANY; do
    run "$cores" good 10 > "$T/out" && r=passed || r=FAILED
    awk -v c="$cores" -v r="$r" '/ of /{n++; v=$5+0; if (min=="" || v<min) min=v; if (v>max) max=v; most=$7} END {print "cores " c ": " r ", " n/4 " runs, " min " to " max " checks a relay, " most " allowed"}' "$T/out"
    [ $r = passed ] || tail -5 "$T/out"
done
for kind in spins untimed; do for cores in 0-4,10-14 $FAST; do
    run "$cores" $kind 1 > "$T/out" && r="NOT refused" || r=refused
    echo "broken relay '$kind' on cores $cores: $r: $(grep -m1 "ring4 idle relay" "$T/out" || tail -1 "$T/out")"
done; done
for cores in 0-4,10-14 0,$FAST $ANY; do
    docker run --rm --name "fix-gpu-host-reads-relays-$$" --cpuset-cpus "$cores" --network none -v "$T:/t:ro" --entrypoint bash "$IMAGE" -c '
        cc -O1 -g -std=gnu11 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread -I/t/include -I/t/tests/oneshot_sim \
            /t/tests/oneshot_sim/simulate.c /t/sparknet/oneshot/_roce_config.c -o /tmp/simulate && time timeout 600 /tmp/simulate' > "$T/out" 2>&1 && r=passed || r=FAILED
    echo "whole simulation on cores $cores: $r, $(awk '/^real/{print $2}' "$T/out")"; [ $r = passed ] || tail -5 "$T/out"
done

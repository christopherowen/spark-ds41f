#!/usr/bin/env bash
# This experiment on the dgx nodes, one part a call. Run it on the node (the ring's head for the ring), from the checkout at this branch.
#   dgx.sh kernel OUT          no engine, about 10 minutes: the tests, the pace bench, the window bench for 1 to 4 Sparks
#   dgx.sh one OUT [ARM ...]   one Spark: before-1 fill-1 fill-2 before-2, about 12 minutes each
#   dgx.sh ring OUT [ARM ...]  the ring: the tests on the head, then the same arms, about 20 minutes each
# An arm that has its result is not run again. ~/weights-in-the-l2/stop stops before the next one. Every part refuses unless the node's hold names this work.
set -uo pipefail
part=$1; mkdir -p "$2" ~/weights-in-the-l2; out=$(realpath "$2"); shift 2; arms=("$@"); (( ${#arms[@]} )) || arms=(before-1 fill-1 fill-2 before-2)
cd "$(git rev-parse --show-toplevel)"; here=experiments/2026-12-28-weights-in-the-l2
site=/usr/local/lib/python3.14/dist-packages/spark_ds41/tilelang
grep -qE "weights-in-the-l2|prefetch-fill-rate" ~/spark-hold.json 2>/dev/null || { echo "the hold on this node does not name this work"; exit 1; }
[[ -z $(git status --porcelain --untracked-files=no) ]] || { echo "the checkout is not clean"; exit 1; }
if [[ $part == kernel ]]; then
    $here/tools/tests.sh "$out/tests.txt" models/test_tilelang_l2_prefetch.py models/test_deepseek_v4_1_l2_schedule.py; echo "tests $?"
    OLD_FILL=1 LINES_SHOWN=3 $here/tools/tests.sh "$out/tests-old-fill.txt" models/test_tilelang_l2_prefetch.py; echo "tests with the old fill $? (1 is right)"
    LINES_SHOWN=2 $here/tools/run.sh "$out" prefetch_pace.py; echo "pace $?"
    for sparks in 1 2 3 4; do LINES_SHOWN=4 $here/tools/run.sh "$out/window-$sparks" window_bench.py "$sparks"; echo "window bench for $sparks: $?"; done
    exit
fi
[[ $part == one || $part == ring ]] || { echo "no part $part"; exit 2; }
before=$here/dgx-$part-before.json fill=$here/dgx-$part-fill.json hosts=(localhost)
[[ $part == ring ]] && mapfile -t hosts < <(jq -r '.nodes[].management_ip' config/nodes-ring4.local.json)
on() { local host=$1; shift; if [[ $host == localhost ]]; then bash -c "$1"; else ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "$1"; fi; }
stop() { bin/spark --cluster-config "$profile" cluster stop --apply > "$to/stop.txt" 2>&1; }
new=$(sha256sum packages/spark_ds41/spark_ds41/tilelang/l2_prefetch_kernel.py | cut -c1-16) old=$(sha256sum $here/before/l2_prefetch_kernel.py | cut -c1-16)
if [[ $part == ring && ! -e $out/tests-done ]]; then # the merged package in the candidate's image: the new fill delivers its lines, the old one does not
    IMAGE=$(python3 -c 'import sys; from spark_ds41f.config import read_cluster; print(read_cluster(sys.argv[1])["container"]["image"])' "$fill") || exit 1; export IMAGE
    LINES_SHOWN=2 $here/tools/tests.sh "$out/tests.txt" models/test_tilelang_l2_prefetch.py models/test_deepseek_v4_1_l2_schedule.py || { echo "the tests failed in $IMAGE"; exit 1; }
    OLD_FILL=1 LINES_SHOWN=2 $here/tools/tests.sh "$out/tests-old-fill.txt" models/test_tilelang_l2_prefetch.py
    grep -q "^FAILED.*test_a_decode_window_arrives_in_the_l2" "$out/tests-old-fill.txt" || { echo "the test of the arriving lines did not fail with the old fill: it shows nothing"; exit 1; }
    touch "$out/tests-done"
fi
for arm in "${arms[@]}"; do
    [[ -e ~/weights-in-the-l2/stop ]] && { echo "stopped before $arm"; exit 3; }
    to=$out/$arm; [[ -e $to/done ]] && continue
    mkdir -p "$to"; profile=$before; [[ $arm == fill-* ]] && profile=$fill
    for host in "${hosts[@]}"; do
        [[ $(on "$host" 'docker ps -q | wc -l') == 0 ]] || { echo "$host: a container runs, or the node does not answer"; exit 1; }
        until (( $(on "$host" "awk '/MemAvailable/{print \$2}' /proc/meminfo") > 110 * 1048576 )); do sleep 2; done
    done
    { date -u +%FT%TZ; hostname; echo "$profile at $(git rev-parse HEAD)"; } > "$to/summary.txt"
    kv=$PWD/cache/weights-in-the-l2/kv; mkdir -p "$kv"; rm -f "$kv/kv_slots.bin" 2>/dev/null || sudo -n rm -f "$kv/kv_slots.bin" # each boot starts without saved prompts
    bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape > "$to/start.txt" 2>&1 || { tail -5 "$to/start.txt"; echo "$arm did not start"; stop; exit 1; }
    for host in "${hosts[@]}"; do
        has=$(on "$host" "docker exec spark-ds41f sha256sum $site/l2_prefetch_kernel.py" | cut -c1-16); want=$old; [[ $arm == fill-* ]] && want=$new
        echo "$host: prefetch kernel $has, this arm's is $want" | tee -a "$to/summary.txt"
        [[ $has == "$want" ]] || { echo "$arm runs the wrong prefetch on $host"; stop; exit 1; }
    done
    if [[ $part == one ]]; then
        timeout 1700 python3 $here/tools/client.py http://127.0.0.1:8000 "$to/client.json" straight,four,mid,long > "$to/client.txt" 2>&1; code=$?; tail -2 "$to/client.txt"
    else
        timeout 1700 bin/spark --cluster-config "$profile" bench --suite $here/ring-suite.json --compare none --label "$arm" --output "$to/suite" > "$to/bench.txt" 2>&1; code=$?; tail -6 "$to/bench.txt"
    fi
    docker logs --timestamps spark-ds41f > "$to/engine.log" 2>&1
    grep -E "l2_prefetch|init engine|startup complete|global_slots" "$to/engine.log" | cut -c1-420 | tail -12 >> "$to/summary.txt"; grep MemAvailable /proc/meminfo >> "$to/summary.txt"
    stop
    (( code == 0 )) || { echo "$arm: the measurement ended with $code"; exit 1; }
    touch "$to/done"; echo "$arm done $(date -u +%T)"
done
echo "all arms done"

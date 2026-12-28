#!/usr/bin/env bash
# This experiment on the dgx nodes, one part a call. Run it on the node (the ring's head for the ring), from the checkout at this branch.
#   dgx.sh kernel OUT          no engine, about 10 minutes: the tests, the pace bench, the window bench for 1 to 4 Sparks
#   dgx.sh one OUT [ARM ...]   one Spark: before-1 fill-1 fill-2 before-2, about 12 minutes each
#   dgx.sh ring OUT [ARM ...]  the ring: the same arms, about 17 minutes each
# An arm that has its result is not run again. ~/weights-in-the-l2/stop stops before the next one. Every part refuses unless the node's hold names this work.
set -uo pipefail
part=$1; mkdir -p "$2" ~/weights-in-the-l2; out=$(realpath "$2"); shift 2; arms=("$@"); (( ${#arms[@]} )) || arms=(before-1 fill-1 fill-2 before-2)
cd "$(git rev-parse --show-toplevel)"; here=experiments/2026-12-28-weights-in-the-l2 c91=experiments/2026-12-27-candidate-91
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
[[ $part == one ]] && { before=$c91/tp1.json fill=$here/dgx-one-fill.json; } || { before=$c91/tp4-dev.json fill=$here/dgx-ring-fill.json; }
want=$(sha256sum packages/spark_ds41/spark_ds41/tilelang/l2_prefetch_kernel.py | cut -c1-16)
git show 0f10e47038a:experiments/2026-12-28-start-kernels-before-reads/client.py > ~/weights-in-the-l2/client.py || exit 1
for arm in "${arms[@]}"; do
    [[ -e ~/weights-in-the-l2/stop ]] && { echo "stopped before $arm"; exit 3; }
    to=$out/$arm; [[ -e $to/done ]] && continue
    mkdir -p "$to"; profile=$before; [[ $arm == fill-* ]] && profile=$fill
    [[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
    until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
    { date -u +%FT%TZ; hostname; echo "$profile at $(git rev-parse HEAD)"; } > "$to/summary.txt"
    bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --empty-kv-cache > "$to/start.txt" 2>&1 || { tail -5 "$to/start.txt"; echo "$arm did not start"; exit 1; }
    has=$(docker exec spark-ds41f sha256sum $site/l2_prefetch_kernel.py | cut -c1-16); echo "prefetch kernel $has, this checkout's is $want" | tee -a "$to/summary.txt"
    [[ ($arm == fill-* && $has == "$want") || ($arm == before-* && $has != "$want") ]] || { echo "$arm runs the wrong prefetch"; bin/spark --cluster-config "$profile" cluster stop --apply > "$to/stop.txt" 2>&1; exit 1; }
    if [[ $part == one ]]; then
        timeout 1700 python3 ~/weights-in-the-l2/client.py http://127.0.0.1:8000 "$to/client.json" straight,four,mid,long > "$to/client.txt" 2>&1; code=$?; tail -2 "$to/client.txt"
    else
        timeout 1700 bin/spark --cluster-config "$profile" bench --suite $here/ring-suite.json --compare none --label "$arm" --output "$to/suite" > "$to/bench.txt" 2>&1; code=$?; tail -6 "$to/bench.txt"
    fi
    docker logs --timestamps spark-ds41f > "$to/engine.log" 2>&1
    grep -E "l2_prefetch|init engine|startup complete|global_slots" "$to/engine.log" | cut -c1-420 | tail -12 >> "$to/summary.txt"; grep MemAvailable /proc/meminfo >> "$to/summary.txt"
    bin/spark --cluster-config "$profile" cluster stop --apply > "$to/stop.txt" 2>&1
    (( code == 0 )) || { echo "$arm: the measurement ended with $code"; exit 1; }
    touch "$to/done"; echo "$arm done $(date -u +%T)"
done
echo "all arms done"

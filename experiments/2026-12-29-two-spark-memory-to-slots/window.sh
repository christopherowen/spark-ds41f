#!/usr/bin/env bash
# window.sh COMMIT END: the boots of dgx1 and dgx2 one after the other, on dgx1 in the checkout of setup.sh. COMMIT is whose package `slots` runs, END is UTC.
# Before it, on both nodes: hold.py take END. ARMS picks other boots or another order, BASE another candidate. `slots` boots only if base-1 left enough memory (room.py). All boots run after the same
# restart of the nodes, or the window ends. A failed boot ends the window, and so does another's request, after the
# boot that runs. If time is short pairs-2 falls away, never base-2. Releases both holds at its end and starts nothing. Results: ~/two-spark-slots-out.
set -uo pipefail
commit=$1 base=${BASE:-a4c9f246de4} end=$(date -d "$2" +%s) out=~/two-spark-slots-out peer=swank@dgx2-internal
export HOLDER=two-spark-slots-and-pairs
cd "$(git rev-parse --show-toplevel)"; here=experiments/2026-12-29-two-spark-memory-to-slots tools=experiments/2026-12-29-two-spark-window
far() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$peer" "cd $PWD && $*"; }
both() { bash -c "$1" && far "$1"; }
left() { echo $(( (end - $(date +%s)) / 60 )); }
finish() {
    echo "$(date -u +%T) $*"; kill $beat 2>/dev/null
    # A node on which a container still runs stays held, so that nobody starts on top of it.
    both 'test -z "$(docker ps -q)" && python3 '$here'/hold.py release' || echo "a container still runs or a hold is not ours: look before anything else starts"
    echo "WINDOW DONE $(date -u +%T)"; exit
}
beat=
both "python3 $here/hold.py check" || { echo "take the holds first, or somebody else asks for a node"; exit 1; }
mkdir -p "$out"; boot_id="cat /proc/sys/kernel/random/boot_id"; up=$(both "$boot_id"); echo "$(date -u +%T) nodes up since: $(both "uptime -s"); free: $(both "grep MemAvailable /proc/meminfo")" | tee "$out/nodes.txt"
( while sleep 120; do both "python3 $here/hold.py beat" || exit; done ) > "$out/heartbeat.txt" 2>&1 & beat=$!
boots=()
for name in ${ARMS:-base-1 pairs-1 slots-1 slots-2 pairs-2 base-2}; do
    [[ -e $out/stop ]] && finish "told to stop"
    both "python3 $here/hold.py check" || finish "no further boot"
    [[ $(both "$boot_id") == "$up" ]] || finish "a node was restarted"
    need=24; [[ $name == pairs-2 ]] && need=46  # with base-2 after it
    (( $(left) >= need )) || { echo "$(date -u +%T) $(left) minutes left, not enough for $name"; continue; }
    case ${name%-*} in base) engine=$base;; pairs) engine=3cac0660898;; slots) engine=$commit;; *) finish "unknown arm $name";; esac
    more=$(python3 -c "import json; a, b = (json.load(open(f'$here/{p}.json'))['set']['expert_offload']['global_slots'] for p in ('slots', 'base')); print(a - b)")
    if [[ $name == slots-* && ! -e $out/slots-1 ]]; then python3 $here/room.py "$out/base-1" $more || { echo "$(date -u +%T) not enough memory for $name"; continue; }; fi
    after=1; [[ $name == pairs-2 ]] && after=0
    AFTER=$after $here/boot.sh "$name" "$engine" "$out" < /dev/null || finish "$name did not finish, see $out/$name"
    boots+=("$name")
    python3 $tools/compare.py "$out" $(printf '%s\n' "${boots[@]}" | grep ^base) $(printf '%s\n' "${boots[@]}" | grep -v ^base) > "$out/compare.txt" 2>&1  # the window can end early
done
cat "$out/compare.txt"; finish "all boots over"

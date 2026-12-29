#!/usr/bin/env bash
# pairs.sh COMMIT HOLDER END: on dgx1, in the window's checkout: eviction by expert pairs with its repair (COMMIT) against round four with the plan, about nine
# minutes a boot: pairs-1 plan-2 pairs-2. plan-1 ran in the window. HOLDER is the holder that both nodes' ~/spark-hold.json name, without dgx1's prefix;
# END is UTC (2026-12-29T12:30:00Z). Results beside the window's boots in ~/two-spark-out, the comparison in ~/two-spark-out/pairs.txt.
set -uo pipefail
pairs=$(git rev-parse --verify "$1^{commit}") || exit 1
holder=$2 end=$(date -d "$3" +%s) plan=263b46c28053b2a85e135716d16862ae75fd3cee out=~/two-spark-out here=experiments/2026-12-29-two-spark-window
far() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 swank@dgx2-internal "$@"; }
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
left() { echo $(( (end - $(date +%s)) / 60 )); }
ours='test "$(python3 -c "import json, os; print(json.load(open(os.path.expanduser(\"~/spark-hold.json\")))[\"holder\"].removeprefix(\"spark-lab: \"))" 2>/dev/null)" = "'$holder'"'
both() { bash -c "$1" && far "$1"; }
cd ~/projects/two-spark-window || stop "no checkout"
both "$ours" || stop "a hold does not name $holder"
both 'test -z "$(docker ps -q)"' || stop "a container runs"
both "sudo -n true" || stop "no sudo for the memory guard"
both "cd ~/projects/two-spark-window && git cat-file -e $pairs:packages/spark_ds41/spark_ds41/expert_slots/cache.py" || stop "a node does not have $pairs"
[[ -f $out/plan-1/client.json ]] || stop "the window's boot plan-1 is not there"
for name in pairs-1 plan-2 pairs-2; do [[ ! -e $out/$name ]] || stop "$name is there from before"; done
boots=(plan-1)
for name in pairs-1 plan-2 pairs-2; do
    (( $(left) >= 11 )) || { echo "$(date -u +%T) no time left for $name"; break; }
    both "$ours" || stop "a hold has changed"
    [[ $name == pairs-* ]] && commit=$pairs || commit=$plan
    $here/arm.sh "$name" "$commit" "$out" < /dev/null || stop "$name did not finish, see $out/$name"
    boots+=("$name")
    python3 $here/compare.py "$out" proven-1 proven-2 $(printf '%s\n' "${boots[@]}" | grep ^plan) $(printf '%s\n' "${boots[@]}" | grep ^pairs) > "$out/pairs.txt" 2>&1
done
cat "$out/pairs.txt"
echo "PAIRS DONE $(date -u +%T), $(left) minutes before the end"

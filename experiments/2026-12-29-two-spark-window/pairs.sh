#!/usr/bin/env bash
# pairs.sh COMMIT HOLDER END: on dgx1, in the window's checkout: eviction by expert pairs (COMMIT) against its base, rounds four to seven, about nine
# minutes a boot: pairs-1 seven-1 seven-2 pairs-2. plan-1, round four with the plan, ran in the window and is compared too. HOLDER is the holder that both nodes' ~/spark-hold.json name, without dgx1's prefix;
# END is UTC (2026-12-29T12:30:00Z). Results beside the window's boots in ~/two-spark-out, the comparison in ~/two-spark-out/pairs.txt.
set -uo pipefail
holder=$2 end=$(date -d "$3" +%s) seven=9a99713388c9bdd72649bcaac9f18c1fe8f3b33c out=~/two-spark-out here=experiments/2026-12-29-two-spark-window
far() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 swank@dgx2-internal "$@"; }
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
left() { echo $(( (end - $(date +%s)) / 60 )); }
ours='test "$(python3 -c "import json, os; print(json.load(open(os.path.expanduser(\"~/spark-hold.json\")))[\"holder\"].removeprefix(\"spark-lab: \"))" 2>/dev/null)" = "'$holder'"'
both() { bash -c "$1" && far "$1"; }
cd ~/projects/two-spark-window || stop "no checkout"
pairs=$(git rev-parse --verify "$1^{commit}") || stop "no commit $1"
both "$ours" || stop "a hold does not name $holder"
both 'test -z "$(docker ps -q)"' || stop "a container runs"
both "sudo -n true" || stop "no sudo for the memory guard"
both "cd ~/projects/two-spark-window && git cat-file -e $pairs:packages/spark_ds41 && git cat-file -e $seven:packages/spark_ds41" || stop "a node does not have $pairs or $seven"
[[ -f $out/plan-1/client.json ]] || stop "the window's boot plan-1 is not there"
for name in pairs-1 seven-1 seven-2 pairs-2; do [[ ! -e $out/$name ]] || stop "$name is there from before"; done
boots=(plan-1)
for name in pairs-1 seven-1 seven-2 pairs-2; do
    (( $(left) >= 11 )) || { echo "$(date -u +%T) no time left for $name"; break; }
    both "$ours" || stop "a hold has changed"
    [[ $name == pairs-* ]] && commit=$pairs || commit=$seven
    $here/arm.sh "$name" "$commit" "$out" < /dev/null || stop "$name did not finish, see $out/$name"
    boots+=("$name")
    python3 $here/compare.py "$out" $(printf '%s\n' "${boots[@]}" | sort -s -t- -k1,1r) > "$out/pairs.txt" 2>&1
done
cat "$out/pairs.txt"
echo "PAIRS DONE $(date -u +%T), $(left) minutes before the end"

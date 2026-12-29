#!/usr/bin/env bash
# chunks.sh [END [HOLDER]]: on dgx1, in the window's checkout, after window.sh has ended well: prompt chunks of 32,768 tokens against 16,384, two boots each, about
# nine minutes a boot. END is UTC, 2026-12-29T07:55:00Z if not given. Same hold, image and package as the arm `plan`. Results: ~/two-spark-out/chunks.
# Runs only if 32K chunks fit: the README calculates that they leave at most 2.1 GiB less than 16K, and 2.5 GiB have to stay available on both nodes.
set -uo pipefail
holder=${2:-one-spark work: two-spark-window} end=$(date -d "${1:-2026-12-29T07:55:00Z}" +%s) first=~/two-spark-out out=~/two-spark-out/chunks here=experiments/2026-12-29-two-spark-window
far() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 swank@dgx2-internal "$@"; }
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
left() { echo $(( (end - $(date +%s)) / 60 )); }
ours='test "$(python3 -c "import json, os; print(json.load(open(os.path.expanduser(\"~/spark-hold.json\")))[\"holder\"].removeprefix(\"spark-lab: \"))" 2>/dev/null)" = "'$holder'"'
both() { bash -c "$1" && far "$1"; }
grep -q "^WINDOW DONE" ~/two-spark-window.txt || stop "the window has not ended well"
both "$ours" || stop "a hold does not name $holder"
both 'test -z "$(docker ps -q)"' || stop "a container runs"
both "sudo -n true" || stop "no sudo for the memory guard"
[[ ! -e $out ]] || stop "$out is there from before"
(( $(left) >= 22 )) || stop "one boot of each does not fit"
cd ~/projects/two-spark-window || stop "no checkout"
lowest=$(python3 $here/memory.py --lowest "$first"/plan-1) || stop "the memory of the boot of plan"
echo "$(date -u +%T) the least memory available in the boot of plan, after its longest prompt: $lowest MiB"
(( lowest >= 4710 )) || stop "32K chunks could leave less than 2.5 GiB: not run"
mkdir "$out"
package=263b46c28053b2a85e135716d16862ae75fd3cee
for name in chunk32k-1 chunk16k-1 chunk16k-2 chunk32k-2; do
    (( $(left) >= 11 )) || { echo "$(date -u +%T) no time left for $name"; break; }
    both "$ours" || stop "a hold has changed"
    CLIENT_GROUPS=chunks $here/arm.sh "$name" "$package" "$out" < /dev/null || stop "$name did not finish, see $out/$name"
    boots+=("$name")
    python3 $here/compare.py "$out" $(printf '%s\n' "${boots[@]}" | grep ^chunk16k) $(printf '%s\n' "${boots[@]}" | grep ^chunk32k) > "$out/compare.txt" 2>&1
done
cat "$out/compare.txt"
echo "CHUNKS DONE $(date -u +%T), $(left) minutes before the end"

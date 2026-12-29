#!/usr/bin/env bash
# start-dgx4.sh [END]   Starts the six boots on dgx4 under the hold "one-spark work: draft-price", which has to be there already.
# END (UTC, 2026-12-29T07:30:00Z if not given) is when they must be over; they take a little over two hours, and nothing starts if
# that does not fit. The order is the same read backwards. The unit tests of the hold run before the first boot; if one fails, nothing boots.
# The checkout is ~/projects/draft-price, as the profiles name it, and the results go to a folder of this node's own.
set -euo pipefail
holder="one-spark work: draft-price" commit=d5e2fba6ba9c0c92e4e330e34295509d8ca28fa9
main=~/projects/spark-ds41f own=~/projects/draft-price out=~/draft-price-out-dgx4 end=${1:-2026-12-29T07:30:00Z}
boots=(without-1 held-1 with-1 with-2 held-2 without-2) need=130  # minutes: 19 a boot, and the tests twice, as turn.sh runs them too
stop() { echo "nothing started: $*"; exit 1; }
[[ $(hostname) == dgx4 ]] || stop "this is $(hostname)"
[[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]] || stop "the hold does not name $holder"
[[ -z $(docker ps -q) ]] || stop "a container runs"
[[ ! -e $out ]] || stop "$out is there from before"
left=$(( ($(date -d "$end" +%s) - $(date +%s)) / 60 ))
(( left >= need )) || stop "$left minutes are left, the boots need $need"
[[ -d $own ]] || { git clone -q --shared --no-checkout "$main" "$own"; git -C "$own" remote set-url origin "$(git -C "$main" remote get-url origin)"; }
[[ -z $(git -C "$own" status --porcelain --untracked-files=no 2>/dev/null | grep -v '^D ') ]] || stop "$own has changes"
git -C "$own" fetch -q origin exp/2026-12-28-draft-price-boots
git -C "$own" checkout -q --detach "$commit"
cd "$own" && mkdir "$out"
{ hostname; date -u +%FT%TZ; echo "$commit, until $end: ${boots[*]}"; sudo -n nvme smart-log /dev/nvme0; } > "$out/node.txt" 2>&1 || true  # the drive's counters before the first boot
cat > "$out/run.sh" <<'R'
cd "$1"; out=$2 holder=$3; shift 3
experiments/2026-12-28-pair-counts-by-row/tests.sh "$out/tests-before" < /dev/null || { echo "STOP $(date -u +%T): a unit test failed, see $out/tests-before: no boots"; exit 1; }
exec experiments/2026-12-28-draft-price-boots/turn.sh "$out" "$holder" "$@"
R
nohup bash "$out/run.sh" "$own" "$out" "$holder" "${boots[@]}" > "$out/turn.txt" 2>&1 < /dev/null &
echo $! > "$out/pid"; sleep 8; echo "$(date -u +%T) $left minutes left, boots: ${boots[*]}"; cat "$out/turn.txt"

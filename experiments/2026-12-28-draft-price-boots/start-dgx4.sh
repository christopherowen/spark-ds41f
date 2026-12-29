#!/usr/bin/env bash
# start-dgx4.sh [END]   Starts the boots on dgx4 under the hold "one-spark work: draft-price", which has to be there already.
# END (UTC, 2026-12-29T04:30:00Z if not given) is when they must be over: six boots take about two hours. If only four fit, the two
# `with` boots are left out; if four do not fit, nothing starts. In both cases the order is the same read backwards.
# The checkout is ~/projects/draft-price, as the profiles name it, and the results go to a folder of this node's own.
set -euo pipefail
holder="one-spark work: draft-price" commit=d5e2fba6ba9c0c92e4e330e34295509d8ca28fa9
main=~/projects/spark-ds41f own=~/projects/draft-price out=~/draft-price-out-dgx4 end=${1:-2026-12-29T04:30:00Z}
stop() { echo "nothing started: $*"; exit 1; }
[[ $(hostname) == dgx4 ]] || stop "this is $(hostname)"
[[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]] || stop "the hold does not name $holder"
[[ -z $(docker ps -q) ]] || stop "a container runs"
[[ ! -e $out ]] || stop "$out is there from before"
left=$(( ($(date -d "$end" +%s) - $(date +%s)) / 60 )) boot=19 tests=7  # minutes
boots=(without-1 held-1 with-1 with-2 held-2 without-2)
(( left >= 6 * boot + tests )) || boots=(without-1 held-1 held-2 without-2)
(( left >= ${#boots[@]} * boot + tests )) || stop "$left minutes are left, four boots need $(( 4 * boot + tests ))"
[[ -d $own ]] || { git clone -q --shared --no-checkout "$main" "$own"; git -C "$own" remote set-url origin "$(git -C "$main" remote get-url origin)"; }
[[ -z $(git -C "$own" status --porcelain --untracked-files=no 2>/dev/null | grep -v '^D ') ]] || stop "$own has changes"
git -C "$own" fetch -q origin exp/2026-12-28-draft-price-boots
git -C "$own" checkout -q --detach "$commit"
cd "$own" && mkdir "$out"
{ hostname; date -u +%FT%TZ; echo "$commit, until $end: ${boots[*]}"; sudo -n nvme smart-log /dev/nvme0; } > "$out/node.txt" 2>&1 || true  # the drive's counters before the first boot
nohup experiments/2026-12-28-draft-price-boots/turn.sh "$out" "$holder" "${boots[@]}" > "$out/turn.txt" 2>&1 < /dev/null &
sleep 8; echo "$(date -u +%T) $left minutes left, boots: ${boots[*]}"; cat "$out/turn.txt"

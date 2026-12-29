#!/usr/bin/env bash
# start-eight.sh COMMIT [END]   Starts eight.sh of COMMIT of this branch on dgx4, under the hold "one-spark work: draft-price", which has to be there.
# END (UTC, 2026-12-29T05:45:00Z if not given) is when all must be over. The tests and six boots take about 135 minutes, and nothing starts if
# they do not fit. RUN=four.sh starts that instead, 90 minutes. Copy it to the node first: it changes the checkout ~/projects/draft-price, which the profiles name.
set -euo pipefail
holder="one-spark work: draft-price" commit=$1 end=${2:-2026-12-29T05:45:00Z}
main=~/projects/spark-ds41f own=~/projects/draft-price out=~/draft-price-out-dgx4 run=${RUN:-eight.sh}
need=135; [[ $run == four.sh ]] && need=90
stop() { echo "nothing started: $*"; exit 1; }
[[ $(hostname) == dgx4 ]] || stop "this is $(hostname)"
[[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]] || stop "the hold does not name $holder"
[[ -z $(docker ps -q) ]] || stop "a container runs"
[[ ! -e $out ]] || stop "$out is there from before"
left=$(( ($(date -d "$end" +%s) - $(date +%s)) / 60 ))
(( left >= need )) || stop "$left minutes are left, the boots need $need"
[[ -d $own ]] || { git clone -q --shared --no-checkout "$main" "$own"; git -C "$own" remote set-url origin "$(git -C "$main" remote get-url origin)"; }
[[ -z $(git -C "$own" status --porcelain --untracked-files=no 2>/dev/null | grep -v '^D ') ]] || stop "$own has changes"
git -C "$own" fetch -q origin exp/2026-12-29-eviction-boots exp/2026-12-28-draft-price-boots exp/2026-12-29-start-checks-package
git -C "$own" checkout -q --detach "$commit"
mkdir "$out"; cp "$own/experiments/2026-12-29-eviction-boots/$run" "$out/run.sh"
{ hostname; date -u +%FT%TZ; echo "$commit, until $end"; sudo -n nvme smart-log /dev/nvme0; } > "$out/node.txt" 2>&1 || true  # the drive's counters before the first boot
nohup bash "$out/run.sh" "$out" "$holder" "$commit" "$end" > "$out/turn.txt" 2>&1 < /dev/null &
echo $! > "$out/pid"; sleep 8; echo "$(date -u +%T) $left minutes left"; cat "$out/turn.txt"

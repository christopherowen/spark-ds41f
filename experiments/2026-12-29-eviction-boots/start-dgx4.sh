#!/usr/bin/env bash
# start-dgx4.sh COMMIT [END]   Waits on dgx4 until the six draft price boots have ended well, then starts turn.sh from COMMIT of this branch, under the same
# hold, "one-spark work: draft-price". Starts nothing if a test or a boot of the first set failed, if a container runs, or if the
# 95 minutes that it needs would end after END (UTC, 2026-12-29T07:30:00Z if not given). Copy it to the node first: it changes the checkout.
set -uo pipefail
holder="one-spark work: draft-price" commit=$1 end=${2:-2026-12-29T07:30:00Z}
own=~/projects/draft-price first=~/draft-price-out-dgx4 out=~/eviction-out-dgx4
stop() { echo "STOP $(date -u +%T): $*: the second set does not start"; exit 1; }
[[ $(hostname) == dgx4 ]] || stop "this is $(hostname)"
[[ ! -e $out ]] || stop "$out is there from before"
[[ -s $first/pid ]] || stop "the first set has not been started"
while kill -0 "$(cat "$first/pid")" 2>/dev/null; do sleep 20; done
grep -q "^TURN DONE" "$first/turn.txt" || stop "the first set did not end well: $(tail -1 "$first/turn.txt")"
! grep -q "not run, see\|^STOP" "$first/turn.txt" || stop "a test or a boot of the first set failed"
for boot in without-1 held-1 with-1 with-2 held-2 without-2; do
    [[ $(tail -1 "$first/$boot/client.txt" 2>/dev/null) == ok ]] || stop "$boot did not finish"
done
[[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]] || stop "the hold does not name $holder"
[[ -z $(docker ps -q) ]] || stop "a container runs"
(( $(date -d "$end" +%s) - $(date +%s) >= 95 * 60 )) || stop "95 minutes do not fit before $end"
git -C "$own" fetch -q origin exp/2026-12-29-eviction-boots && git -C "$own" checkout -q --detach "$commit" || stop "the checkout of $commit"
cd "$own" && mkdir "$out" || stop "the results' folder"
{ hostname; date -u +%FT%TZ; echo "$commit, until $end"; sudo -n nvme smart-log /dev/nvme0; } > "$out/node.txt" 2>&1  # the drive's counters before the first boot
echo "$(date -u +%T) the first set has ended well, the second starts"
exec experiments/2026-12-29-eviction-boots/turn.sh "$out" "$holder"

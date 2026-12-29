#!/usr/bin/env bash
# on-node.sh pair|limits   On a node that nobody holds: the second pair of the read-ahead (17 minutes), or the engine with other limits (20 minutes).
# Claims the node only if nobody holds it (or the hold already has this name), keeps the heartbeat while it works, and removes the hold at the end only if it still
# has this name. The part that claims and gives back ran on dgx2 on 29 December; the choice of the two sets has not run yet.
set -uo pipefail
name=read-ahead-boot tip=aae0007ffbc base=ac488f6223c W=~/read-ahead hold=~/spark-hold.json
say() { echo "$(date -u +%T) $*"; }
mine() { [[ $(jq -r .holder $hold 2> /dev/null) == *"one-spark work: $name"* ]]; }
[[ -z $(docker ps -q) ]] || { say "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
if ! mine; then
    now=$(date -u +%FT%TZ); f=$hold.claim.$$
    jq -n --arg h "one-spark work: $name" --arg n "$now" --arg e "$(date -u -d '+30 minutes' +%FT%TZ)" --arg host "$(hostname)" \
        '{holder: $h, since: $n, expected_end: $e, heartbeat: $n, nodes: [$host], window: "one node, two boots of one Spark", rule: "one engine on this node: no other work here", at_the_end: "remove this file and start nothing"}' > $f
    ln $f $hold 2> /dev/null || { say "held: $(jq -r .holder $hold)"; rm -f $f; exit 1; }
    rm -f $f
fi
say "the hold: $(jq -r '.holder + " until " + (.expected_end // "open")' $hold)"
(while sleep 60; do mine && { t=$hold.beat.$$; jq --arg n "$(date -u +%FT%TZ)" '.heartbeat = $n' $hold > $t && mv $t $hold; }; done) & beat=$!
trap 'kill $beat; if mine; then rm -f $hold; say "hold removed"; fi; say "containers: $(docker ps -q | wc -l)"' EXIT
mkdir -p $W; [[ -d $W/repo ]] || git clone -q --no-checkout --reference ~/projects/spark-ds41f https://github.com/christopherowen/spark-ds41f.git $W/repo || exit 1
cd $W/repo && git fetch -q origin && git checkout -q --detach $tip && [[ -z $(git status --porcelain) ]] || { say "no clean checkout"; exit 1; }
say "$(hostname), up since $(date -u -d "$(uptime -s)" +%FT%TZ), free memory by block size: $(awk '{print $4": "$5" "$6" "$7" "$8" "$9" "$10" "$11" "$12" "$13" "$14" "$15" "$16" "$17" "$18}' /proc/buddyinfo | tail -1)"
boot() { HOLDER=$name bash experiments/2026-12-29-read-ahead-in-attention/boot.sh $W/$1 "$(date -u -d "+$2 minutes" +%H%M)"; }
case ${1:-} in
    pair) PACKAGE=$base boot without-2 11; PACKAGE=HEAD boot with-2 11 ;;  # the first pair had it the other way round
    limits) SET=more boot limits 23 ;;
    *) say "pair or limits" ;;
esac
say "ALL DONE"

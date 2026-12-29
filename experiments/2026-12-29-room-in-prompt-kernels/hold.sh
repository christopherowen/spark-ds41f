#!/usr/bin/env bash
# hold.sh set END_ISO | beat | drop     this node's hold for the kernel timings; never touches a hold of someone else
me="kernel timings: prompt kernels" f=~/spark-hold.json
holder() { jq -r .holder $f 2> /dev/null; }
case $1 in
set) if [[ -e $f && $(holder) != "$me" ]]; then echo "held by: $(holder)"; exit 1; fi
    [[ -z $(docker ps -q) ]] || { echo "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
    jq -n --arg h "$me" --arg t "$(date -u +%FT%TZ)" --arg e "$2" --arg n "$(hostname)" '{holder: $h, since: $t, expected_end: $e, heartbeat: $t, nodes: [$n], rule: "unit tests and kernel timings; one more container of unit tests (12 GiB, cores 0-4) only by agreement and not beside the timings; nothing else on this node"}' > $f; cat $f;;
beat) while [[ $(holder) == "$me" ]]; do jq --arg t "$(date -u +%FT%TZ)" '.heartbeat=$t' $f > $f.new && mv $f.new $f; sleep 45; done;;
drop) [[ $(holder) == "$me" ]] && rm $f; ls $f 2> /dev/null || echo "no hold";;
esac

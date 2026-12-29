#!/usr/bin/env bash
# hold.sh take NAME END | drop NAME    A hold of this node (~/spark-hold.json) for one visit. END is HHMM (UTC).
# take: writes the file only if there is none, and refreshes its heartbeat every minute until it is dropped, names somebody else, or END is ten minutes past.
# drop: removes the file only if it names NAME.
set -uo pipefail
hold=~/spark-hold.json what=${1:?take or drop} name="one-spark work: ${2:?NAME}"
holder() { jq -r .holder $hold 2> /dev/null; }
case $what in
take)
    end=${3:?END}; until=$(date -u -d "${end:0:2}:${end:2:2}" +%s)
    jq -n --arg h "$name" --arg s "$(date -u +%FT%TZ)" --arg e "$(date -u -d @$until +%FT%TZ)" '{holder: $h, since: $s, expected_end: $e, heartbeat: $s,
        rule: "no GPU experiments, restarts, cluster sync or serving changes while this file exists", at_the_end: "remove this file and start nothing"}' > $hold.$$ || exit 1
    ln $hold.$$ $hold 2> /dev/null || { echo "there is a hold: $(holder)"; rm -f $hold.$$; exit 1; }  # a link fails if the name is taken
    rm -f $hold.$$; echo "held by $(holder) until $end UTC"
    setsid -f bash -c 'while sleep 60; do [[ $(jq -r .holder '"$hold"' 2> /dev/null) == "$0" ]] && (( $(date +%s) < $1 + 600 )) || exit
        jq --arg t "$(date -u +%FT%TZ)" ".heartbeat = \$t" '"$hold"' > '"$hold"'.beat && mv '"$hold"'.beat '"$hold"'; done' "$name" "$until" > /dev/null 2>&1 < /dev/null ;;
drop) [[ $(holder) == "$name" ]] && rm -f $hold && echo "dropped" || { echo "not mine: $(holder)"; exit 1; } ;;
*) exit 1 ;;
esac

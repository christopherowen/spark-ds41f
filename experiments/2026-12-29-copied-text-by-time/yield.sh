#!/usr/bin/env bash
# yield.sh SCRIPT   beside my series SCRIPT (a path) on dgx4: looks every two minutes whether ~/spark-request.json on dgx1 asks for dgx4, for all nodes or names none. If so the series ends after its running boot:
# the hold's holder loses the words that the series looks for before each boot, this script keeps the heartbeat until the series has ended, and then removes the hold. Without a request it removes the hold when the series is over.
set -uo pipefail
series=$1; say() { echo "$(date -u +%T) $*"; }
runs() { pgrep -f "bash $series" > /dev/null; }
hold() { python3 - "$1" <<'H'
import fcntl, json, os, sys, time
from pathlib import Path
path = Path.home() / "spark-hold.json"
with open(Path.home() / "spark-hold.lock", "a") as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    found = json.loads(path.read_text()) if path.exists() else {}
    if not found.get("holder", "").startswith("one-spark tests:"):
        sys.exit("the hold is not mine")
    if sys.argv[1] == "remove":
        path.unlink(); sys.exit()
    if sys.argv[1] == "last":
        found["holder"] = "one-spark tests: the last boot of my series, then dgx4 is free"
    found["heartbeat"] = time.strftime("%FT%TZ", time.gmtime())
    new = path.with_name(f"spark-hold.json.{os.getpid()}"); new.write_text(json.dumps(found, indent=2) + "\n"); os.replace(new, path)
H
}
asked=
while runs; do
    if [[ -z $asked ]]; then
        request=$(timeout 15 ssh -o BatchMode=yes dgx1 'cat ~/spark-request.json 2> /dev/null')
        if [[ -n $request && ( $request == *dgx4* || $request != *dgx[1-3]* || $request == *'"all'* ) ]]; then
            asked=1; hold last; say "REQUEST: $(tr -s ' \n' ' ' <<< "$request" | cut -c1-400)"
        fi
    else hold beat; fi
    sleep 120 & wait $!
done
hold remove && say "the series has ended, my hold is removed"

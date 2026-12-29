#!/usr/bin/env bash
# One start of this commit on the ring of four, with a few requests, from dgx1 and outside the checkout:   run.sh COMMIT LAST
# COMMIT: this folder's published commit. LAST (hh:mm UTC): no request begins after it, and an engine that is not ready by then is stopped; the nodes are empty about two minutes later.
# Every node needs a hold that names four-spark-start and no running container. ~/four-spark-start/over.tar holds sparknet/, roce/ and tokenizers/ (README).
# Puts the shared checkouts on COMMIT and afterwards back to what they were on. Starts nothing afterwards. Results: ~/four-spark-start/out.
set -uo pipefail
commit=$1 last=$(date -u -d "today $2" +%s) work=~/four-spark-start here=experiments/2026-12-29-four-spark-start name=spark-ds41f-four-spark-start
profile=$here/ring.json out=$work/out hosts=(10.0.1.71 10.0.1.72 10.0.1.73 10.0.1.74)
mkdir -p "$out"; cd ~/projects/spark-ds41f || exit 1
on() { ssh -n -o BatchMode=yes -o ConnectTimeout=8 "$1" "$2"; }
every() {  # the same command on all nodes at once, each line with its node's name; fails if one of them fails
    local host pids=() bad=0
    for host in "${hosts[@]}"; do { on "$host" "$1" 2>&1; echo "exit $?"; } > "$out/.every-$host" & pids+=($!); done; wait "${pids[@]}"
    for host in "${hosts[@]}"; do grep -v '^exit [0-9]*$' "$out/.every-$host" | sed "s/^/dgx${host: -1}: /"; [[ $(tail -1 "$out/.every-$host") == "exit 0" ]] || { bad=1; echo "dgx${host: -1}: failed"; }; rm -f "$out/.every-$host"; done
    return $bad
}
say() { echo "$(date -u +%T) $*" | tee -a "$out/summary.txt"; }
every 'python3 -c "import json, os; h = json.load(open(os.path.expanduser(\"~/spark-hold.json\"))); assert \"four-spark-start\" in h[\"holder\"], h[\"holder\"]"
    [ -z "$(docker ps -q)" ] || { echo "a container runs"; exit 1; }
    cd ~/projects/spark-ds41f && [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the checkout is not clean"; exit 1; }
    [ "$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)" -gt 60 ] || { echo "less than 60 GB free"; exit 1; }
    for i in $(seq 60); do [ $(awk "/MemAvailable/{print \$2}" /proc/meminfo) -gt $((110 * 1048576)) ] && break; sleep 2; done
    [ $(awk "/MemAvailable/{print \$2}" /proc/meminfo) -gt $((110 * 1048576)) ] || { echo "less than 110 GiB available"; exit 1; }' || { echo "nothing started"; exit 1; }
finish() {
    say "stopping"
    every "docker logs --timestamps $name > ~/four-spark-start/engine.log 2>&1; docker inspect $name --format '{{.State.Status}} exit {{.State.ExitCode}} oom {{.State.OOMKilled}}' 2>/dev/null; true" >> "$out/summary.txt"
    bin/spark --cluster-config $profile cluster stop --apply --remove --parallel > "$out/stop.txt" 2>&1; echo "stop exit $?" >> "$out/summary.txt"
    every 'cd ~/four-spark-start; [ -s sampler ] && kill $(cat sampler) 2>/dev/null; rm -f sampler
        [ -z "$(docker ps -q)" ] || { echo "a container still runs"; exit 1; }
        cd ~/projects/spark-ds41f && sudo -n rm -rf cache/four-spark-start && git checkout -q "$(cat ~/four-spark-start/found)" && echo "checkout at $(git log -1 --format=%h), $(git status --porcelain --untracked-files=no | wc -l) changed files"
        read -r at low < <(sort -n -k2,2 ~/four-spark-start/memory.txt | awk "NF == 2" | head -1); echo "lowest available memory $(awk "BEGIN{printf \"%.2f\", $low / 1048576}") GiB at $(date -u -d @$at +%T)"
        awk "/MemAvailable/{printf \"now %.1f GiB available\n\", \$2 / 1048576}" /proc/meminfo' | tee -a "$out/summary.txt"
    for host in "${hosts[@]}"; do scp -q -o BatchMode=yes "$host:four-spark-start/engine.log" "$out/dgx${host: -1}.log"; scp -q -o BatchMode=yes "$host:four-spark-start/memory.txt" "$out/dgx${host: -1}.memory"; done
    say "the nodes are empty"
}
every 'mkdir -p ~/four-spark-start; cd ~/projects/spark-ds41f; { git symbolic-ref -q --short HEAD || git rev-parse HEAD; } > ~/four-spark-start/found; cat ~/four-spark-start/found' | tee -a "$out/summary.txt"
trap finish EXIT
git fetch -q origin exp/2026-12-29-four-spark-start && git checkout -q --detach "$commit" || { say "no commit $commit"; exit 1; }
timeout 240 bin/spark --cluster-config $profile cluster sync --apply --revision "$commit" > "$out/sync.txt" 2>&1 || { tail -5 "$out/sync.txt"; say "the sync failed"; exit 1; }
for host in "${hosts[@]:1}"; do scp -q -o BatchMode=yes $work/over.tar "$host:four-spark-start/over.tar" & done; wait
every 'cd ~/projects/spark-ds41f && sudo -n rm -rf cache/four-spark-start && mkdir -p cache/four-spark-start/kv && tar -x -C cache/four-spark-start -f ~/four-spark-start/over.tar && sha256sum ~/four-spark-start/over.tar | cut -c1-16
    cd ~/four-spark-start; nohup sh -c "while :; do echo \$(date +%s) \$(awk \"/MemAvailable/{print \\\$2}\" /proc/meminfo); sleep 0.5; done" > memory.txt 2>/dev/null < /dev/null & echo $! > ~/four-spark-start/sampler' | tee -a "$out/summary.txt"
say "starting $(git log -1 --format=%h), package $(git rev-parse HEAD:packages/spark_ds41/spark_ds41 | cut -c1-12)"
from=$(date +%s)
timeout $((last - from)) bin/spark --cluster-config $profile cluster start --apply > "$out/start.txt" 2>&1; code=$?
say "start exit $code after $(($(date +%s) - from)) s: $(tail -1 "$out/start.txt" | cut -c1-300)"
(( code == 0 )) || { grep -nE "ERROR|FAIL|refus|Traceback" "$out/start.txt" | head -20 | tee -a "$out/summary.txt"; exit 1; }
# The three new patches of SparkNet are in the running engine: the files that it has, the library that its processes have loaded, and the memory that they hold locked.
files='cd /usr/local/lib/python3.14/dist-packages/sparknet && find . -name "*.pyc" -prune -o -type f -print | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16'
every "echo \"SparkNet's files \$(docker exec $name sh -c '$files')\"
    for pid in \$(docker top $name -eo pid | tail -n +2); do sudo -n grep -oE '/opt/sparknet/roce/[^ ]*|[^ ]*sparknet[^ ]*\\.so' /proc/\$pid/maps 2>/dev/null; done | sort | uniq -c | head -5
    docker exec $name sh -c 'sha256sum /opt/sparknet/roce/*' | cut -c1-16,65-140
    sudo -n python3 ~/projects/spark-ds41f/$here/locked.py $name" | tee -a "$out/summary.txt" || { say "a node holds no locked memory, or could not be asked"; }
left() { echo $((last - $(date +%s))); }
timeout $(($(left) + 60)) python3 $here/requests.py http://127.0.0.1:8000 ~/projects/two-spark-window/cache/two-spark-source "$out/requests.json" $(($(left) > 0 ? $(left) : 0)) > "$out/requests.txt" 2>&1
tail -2 "$out/requests.txt" | tee -a "$out/summary.txt"
# The recorded check of candidate-91 on this ring: 7b4a6554e315 and 3a73fccb642e without thinking, 5ec5cb8ff2f4 and 8a1b3c577df0 with it.
for thinking in false true; do
    (( $(left) > 60 )) || { say "determinism with thinking $thinking left out: no time"; continue; }
    more=(); [[ $thinking == true ]] && more=(--extra-body '{"chat_template_kwargs": {"thinking": true}}')
    timeout $(($(left) + 30)) python3 scripts/sonar_determinism.py http://127.0.0.1:8000 --wide "${more[@]}" > "$out/determinism-$thinking.jsonl" 2> "$out/determinism-$thinking.err"; code=$?
    say "determinism with thinking $thinking, exit $code: $(tail -1 "$out/determinism-$thinking.jsonl" | grep -oE '"(identical|reference_sha256|reference_text_sha256)": ("[0-9a-f]{12}|true|false)' | tr '\n' ' ')"
done
curl -s http://127.0.0.1:8000/health -o /dev/null -w "health %{http_code}\n" | tee -a "$out/summary.txt"

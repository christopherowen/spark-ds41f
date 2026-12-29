#!/usr/bin/env bash
# Boots on the ring of four, from dgx1 and outside the checkout:   ring.sh COMMIT LAST ARM=COMMIT ... -- BOOT ...
#   ring.sh COMMIT 16:15 base=COMMIT kernels=COMMIT fill=COMMIT -- fill-1 base-1 kernels-1 kernels-2 base-2 fill-2
# COMMIT: this folder's published commit, whose tp4.json names the image. ARM=COMMIT: whose spark_ds41 a boot runs. Full names, all 40 digits: git fetches no others. LAST (hh:mm UTC): no boot begins with less than
# 20 minutes before it, and what still runs then is stopped. A boot: start, ring-suite.json (about 14 minutes, the suite of 2026-12-28-weights-in-the-l2) and short_prompts.py.
# Every node needs a hold whose holder names kernels-for-the-ring, and no container. Puts the shared checkouts on COMMIT and afterwards back. PLAN=1: looks, and starts nothing.
# Results: ~/kernels-for-the-ring/out. A boot that is done is not run again. The first one that fails ends the series; ~/kernels-for-the-ring/stop ends it before the next one.
set -uo pipefail
commit=$1 last=$(date -u -d "today $2" +%s); shift 2; declare -A arms; while (( $# )) && [[ $1 != -- ]]; do arms[${1%%=*}]=${1#*=}; shift; done; shift; boots=("$@")
work=~/kernels-for-the-ring here=experiments/2026-12-29-kernels-for-the-ring name=spark-ds41f-kernels-ring url=http://127.0.0.1:8000 source=~/projects/two-spark-window/cache/two-spark-source
profile=$here/ring.json out=$work/out hosts=(10.0.1.71 10.0.1.72 10.0.1.73 10.0.1.74)
mkdir -p "$out"; cd ~/projects/spark-ds41f || exit 1
on() { ssh -n -o BatchMode=yes -o ConnectTimeout=8 "$1" "$2"; }
every() {  # the same command on all nodes at once, each line with its node's name; fails if one of them fails
    local host pids=() bad=0 all; all=$(mktemp -d)
    for host in "${hosts[@]}"; do { on "$host" "$1" 2>&1; echo "exit $?"; } > "$all/$host" & pids+=($!); done; wait "${pids[@]}"
    for host in "${hosts[@]}"; do grep -v '^exit [0-9]*$' "$all/$host" | sed "s/^/dgx${host: -1}: /"; [[ $(tail -1 "$all/$host") == "exit 0" ]] || { bad=1; echo "dgx${host: -1}: failed"; }; done
    rm -r "$all"; return $bad
}
say() { echo "$(date -u +%T) $*" | tee -a "$out/summary.txt"; }
left() { echo $((last - $(date +%s))); }
ready='python3 -c "import json, os; h = json.load(open(os.path.expanduser(\"~/spark-hold.json\"))); assert \"kernels-for-the-ring\" in h[\"holder\"], h[\"holder\"]" || exit 1
    [ -z "$(docker ps -q)" ] || { echo "a container runs"; exit 1; }
    [ "$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)" -gt 60 ] || { echo "less than 60 GB free"; exit 1; }
    for i in $(seq 90); do [ $(awk "/MemAvailable/{print \$2}" /proc/meminfo) -gt $((110 * 1048576)) ] && break; sleep 2; done
    [ $(awk "/MemAvailable/{print \$2}" /proc/meminfo) -gt $((110 * 1048576)) ] || { echo "less than 110 GiB available"; exit 1; }'
every "$ready"'
    cd ~/projects/spark-ds41f && [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the checkout is not clean"; exit 1; }' || { echo "nothing started"; exit 1; }
for boot in "${boots[@]}"; do [[ -n ${arms[${boot%-*}]:-} ]] || { echo "no commit for $boot"; exit 1; }; done
for id in "$commit" "${arms[@]}"; do [[ $id =~ ^[0-9a-f]{40}$ ]] || { echo "not a full commit name: $id"; exit 1; }; done
[[ -d $source ]] || { echo "the texts for short_prompts.py are missing"; exit 1; }
git fetch -q origin "$commit" "${arms[@]}" || { echo "a commit is missing"; exit 1; }
for arm in "${!arms[@]}"; do
    git archive "${arms[$arm]}:packages/spark_ds41" spark_ds41 > "$work/$arm.tar" || exit 1
    echo "$arm: $(git log -1 --format='%h %s' "${arms[$arm]}"), package $(git rev-parse "${arms[$arm]}:packages/spark_ds41/spark_ds41" | cut -c1-12)" | tee -a "$out/summary.txt"
done
beat() {  # keeps the holds' heartbeats while this script runs
    while sleep 50; do
        every 'jq -e ".holder | contains(\"kernels-for-the-ring\")" ~/spark-hold.json > /dev/null && jq --arg t "$(date -u +%FT%TZ)" ".heartbeat=\$t" ~/spark-hold.json > ~/.kernels-hold.new && mv ~/.kernels-hold.new ~/spark-hold.json' > /dev/null
    done
}
stop() {  # stops this script's engine, and keeps its logs
    every "docker logs --timestamps $name > ~/kernels-for-the-ring/engine.log 2>&1; docker inspect $name --format '{{.State.Status}} exit {{.State.ExitCode}} oom {{.State.OOMKilled}}' 2>/dev/null; true" >> "$to/summary.txt"
    bin/spark --cluster-config $profile cluster stop --apply --remove --parallel > "$to/stop.txt" 2>&1; echo "stop exit $?" >> "$to/summary.txt"
    for host in "${hosts[@]}"; do scp -q -o BatchMode=yes "$host:kernels-for-the-ring/engine.log" "$to/dgx${host: -1}.log"; done; running=""
}
finish() {
    [[ -n ${running:-} ]] && stop; [[ -n ${beater:-} ]] && kill "$beater" 2> /dev/null
    every '[ -z "$(docker ps -q)" ] || { echo "a container still runs"; exit 1; }
        cd ~/projects/spark-ds41f && sudo -n rm -rf cache/kernels-for-the-ring && git checkout -q "$(cat ~/kernels-for-the-ring/found)" && echo "checkout at $(git log -1 --format=%h), $(git status --porcelain --untracked-files=no | wc -l) changed files"' | tee -a "$out/summary.txt"
    say "the end"
}
every 'mkdir -p ~/kernels-for-the-ring; cd ~/projects/spark-ds41f; { git symbolic-ref -q --short HEAD || git rev-parse HEAD; } > ~/kernels-for-the-ring/found; cat ~/kernels-for-the-ring/found' | tee -a "$out/summary.txt"
trap finish EXIT; to=$out
git checkout -q --detach "$commit" || exit 1
timeout 240 bin/spark --cluster-config $profile cluster sync --apply --revision "$commit" > "$out/sync.txt" 2>&1 || { tail -5 "$out/sync.txt"; say "the sync failed"; exit 1; }
for host in "${hosts[@]:1}"; do scp -q -o BatchMode=yes "$work"/*.tar "$host:kernels-for-the-ring/" & done; wait
beat & beater=$!
for boot in "${boots[@]}"; do
    to=$out/$boot arm=${boot%-*}; [[ -e $to/done ]] && continue
    [[ -e $work/stop ]] && { say "stopped before $boot"; exit 3; }
    (( $(left) > 1200 )) || { say "no time left for $boot"; exit; }
    mkdir -p "$to"; every "$ready" | tee -a "$to/summary.txt" || exit 1
    every "cd ~/projects/spark-ds41f && sudo -n rm -rf cache/kernels-for-the-ring && mkdir -p cache/kernels-for-the-ring/kv cache/kernels-for-the-ring/arm && tar -x -C cache/kernels-for-the-ring/arm -f ~/kernels-for-the-ring/$arm.tar && sha256sum ~/kernels-for-the-ring/$arm.tar | cut -c1-16" | tee -a "$to/summary.txt" || exit 1
    [[ -n ${PLAN:-} ]] && { bin/spark --cluster-config $profile cluster start; continue; }
    say "$boot starts, package of ${arms[$arm]}"; from=$(date +%s) running=yes
    timeout $(($(left) - 60)) bin/spark --cluster-config $profile cluster start --apply > "$to/start.txt" 2>&1; code=$?
    say "$boot start exit $code after $(($(date +%s) - from)) s: $(grep -m1 '^ *code:' "$to/start.txt")"
    (( code == 0 )) || { grep -nE "ERROR|FAIL|refus|Traceback" "$to/start.txt" | head -20 | tee -a "$to/summary.txt"; exit 1; }
    package=$(git rev-parse "${arms[$arm]}:packages/spark_ds41/spark_ds41" | cut -c1-12)
    grep -qE "^ *code: +spark_ds41 $package " "$to/start.txt" || { say "$boot does not run the package $package"; exit 1; }
    timeout $(($(left) - 30)) bin/spark --cluster-config $profile bench --suite $here/ring-suite.json --compare none --label "$boot" --output "$to/suite" > "$to/bench.txt" 2>&1; code=$?
    say "$boot suite exit $code: $(tail -1 "$to/bench.txt" | cut -c1-200)"
    (( code == 0 )) || exit 1
    timeout 200 python3 $here/short_prompts.py $url "$source" "$to/short.json" 170 > "$to/short.txt" 2>&1; code=$?
    say "$boot short prompts exit $code, errors in the head's log: $(docker logs $name 2>&1 | grep -cE ' ERROR |Traceback')"
    stop; (( code == 0 )) || exit 1; touch "$to/done"
done
say "all boots done"

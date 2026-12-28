#!/usr/bin/env bash
# The attention route on the ring of four, from the ring's head: ring.sh [ARM ...]     before-1 with-1 with-2 before-2, about 17 minutes each
# Every node needs a hold whose holder names attention-route, and no running container. The holds and their heartbeats belong to whoever wrote them.
# Puts the shared checkouts on this commit and afterwards back to what it found, and removes its own folder for saved prompts. Start it from outside the checkout:
#   mkdir -p ~/attention-route && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-28-attention-route \
#     && git show FETCH_HEAD:experiments/2026-12-28-attention-route/ring.sh > ~/attention-route/ring.sh \
#     && setsid -f bash ~/attention-route/ring.sh > ~/attention-route/ring.txt 2>&1 < /dev/null
# An arm that has its result is not run again. ~/attention-route/stop stops before the next one. Results: ~/attention-route/runs.
set -uo pipefail
work=~/attention-route here=experiments/2026-12-28-attention-route file=packages/spark_ds41/spark_ds41/tilelang/sparse_mla.py
arms=("$@"); (( ${#arms[@]} )) || arms=(before-1 with-1 with-2 before-2)
mkdir -p $work/runs; cd ~/projects/spark-ds41f || exit 1
mapfile -t hosts < <(jq -r '.nodes[].management_ip' config/nodes-ring4.local.json); (( ${#hosts[@]} == 4 )) || { echo "no ring of four in config/nodes-ring4.local.json"; exit 1; }
on() { ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" "$2"; }
named() { local host; for host in "${hosts[@]}"; do [[ $(on "$host" 'jq -r .holder ~/spark-hold.json 2>/dev/null') == *attention-route* ]] || { echo "$host: the hold does not name attention-route"; return 1; }; done; }
named || exit 1
for host in "${hosts[@]}"; do
    [[ $(on "$host" 'docker ps -q | wc -l') == 0 ]] || { echo "$host: a container runs, or the node does not answer"; exit 1; }
    [[ $(on "$host" 'cd ~/projects/spark-ds41f && git status --porcelain --untracked-files=no | wc -l') == 0 ]] || { echo "$host: the checkout is not clean"; exit 1; }
    (( $(on "$host" "df -BG --output=avail ~ | tail -1 | tr -dc 0-9") > 60 )) || { echo "$host: less than 60 GB free"; exit 1; }
done
back() {
    for host in "${hosts[@]}"; do
        on "$host" 'cd ~/projects/spark-ds41f && [[ -s ~/attention-route/found ]] && git checkout -q "$(cat ~/attention-route/found)" && rm ~/attention-route/found
            [[ -z $(docker ps -q) ]] && { rm -rf cache/attention-route 2>/dev/null || sudo -n rm -rf cache/attention-route; }; echo "$(hostname): checkout at $(git log --oneline -1), $(date -u +%T)"'
    done
}
trap back EXIT
for host in "${hosts[@]}"; do on "$host" 'mkdir -p ~/attention-route; cd ~/projects/spark-ds41f; [[ -s ~/attention-route/found ]] || { git symbolic-ref -q --short HEAD || git rev-parse HEAD; } > ~/attention-route/found'; done
git fetch -q origin exp/2026-12-28-attention-route && git checkout -q --detach FETCH_HEAD || exit 1
bin/spark --cluster-config $here/ring-with.json cluster sync --apply --revision "$(git rev-parse HEAD)" || exit 1
want=$(sha256sum $file | cut -c1-16) base=$(git show "22cf6915478:$file" | sha256sum | cut -c1-16)
stop() { bin/spark --cluster-config "$profile" cluster stop --apply > "$to/stop.txt" 2>&1; }
for arm in "${arms[@]}"; do
    [[ -e $work/stop ]] && { echo "stopped before $arm"; exit 3; }
    named || exit 1
    to=$work/runs/$arm; [[ -e $to/done ]] && continue
    mkdir -p "$to"; profile=$here/ring-before.json expect=$base; [[ $arm == with-* ]] && { profile=$here/ring-with.json; expect=$want; }
    for host in "${hosts[@]}"; do
        [[ $(on "$host" 'docker ps -q | wc -l') == 0 ]] || { echo "$host: a container runs"; exit 1; }
        until (( $(on "$host" "awk '/MemAvailable/{print \$2}' /proc/meminfo") > 110 * 1048576 )); do sleep 2; done
    done
    { date -u +%FT%TZ; echo "$profile at $(git rev-parse HEAD)"; } > "$to/summary.txt"
    bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape > "$to/start.txt" 2>&1 || { tail -5 "$to/start.txt"; echo "$arm did not start"; stop; exit 1; }
    for host in "${hosts[@]}"; do
        has=$(on "$host" "docker exec spark-ds41f sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/tilelang/sparse_mla.py" | cut -c1-16)
        echo "$host: attention file $has, expected $expect" | tee -a "$to/summary.txt"
        [[ $has == "$expect" ]] || { echo "$arm runs another attention file on $host"; stop; exit 1; }
    done
    timeout 1700 bin/spark --cluster-config "$profile" bench --suite $here/ring-suite.json --compare none --label "$arm" --output "$to/suite" > "$to/bench.txt" 2>&1; code=$?; tail -6 "$to/bench.txt"
    docker logs --timestamps spark-ds41f > "$to/engine.log" 2>&1
    grep -E "init engine|startup complete" "$to/engine.log" | cut -c1-300 >> "$to/summary.txt"; grep MemAvailable /proc/meminfo >> "$to/summary.txt"
    stop
    (( code == 0 )) || { echo "$arm: the measurement ended with $code"; exit 1; }
    touch "$to/done"; echo "$arm done $(date -u +%T)"
done
echo "all arms done"

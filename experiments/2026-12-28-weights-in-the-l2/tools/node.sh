#!/usr/bin/env bash
# All of it on one dgx node: node.sh [kernel] [one]; on the ring, from its head: node.sh ring      (without a word: kernel one)
# Every node used needs a hold whose holder names weights-in-the-l2, and no running container. Keeps the heartbeats while it runs, puts the shared checkouts on this
# branch and afterwards back to what it found, and removes its folder for saved prompts. Results: ~/weights-in-the-l2/runs. Start it from outside the checkout, which changes:
#   mkdir -p ~/weights-in-the-l2 && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-prefetch-rate-on-the-ring \
#     && git show FETCH_HEAD:experiments/2026-12-28-weights-in-the-l2/tools/node.sh > ~/weights-in-the-l2/node.sh \
#     && setsid -f bash ~/weights-in-the-l2/node.sh > ~/weights-in-the-l2/node.txt 2>&1 < /dev/null
set -uo pipefail
work=~/weights-in-the-l2 branch=exp/2026-12-29-prefetch-rate-on-the-ring here=experiments/2026-12-28-weights-in-the-l2; parts=("$@"); (( ${#parts[@]} )) || parts=(kernel one)
mkdir -p $work/runs; cd ~/projects/spark-ds41f || exit 1
hosts=(localhost); [[ " ${parts[*]} " == *" ring "* ]] && mapfile -t hosts < <(jq -r '.nodes[].management_ip' config/nodes-ring4.local.json)
on() { local host=$1; shift; if [[ $host == localhost ]]; then bash -c "$1"; else ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "$1"; fi; }
named() { local host; for host in "${hosts[@]}"; do [[ $(on "$host" 'jq -r .holder ~/spark-hold.json 2>/dev/null') == *weights-in-the-l2* ]] || { echo "$host: the hold does not name weights-in-the-l2"; return 1; }; done; }
named || exit 1
for host in "${hosts[@]}"; do
    [[ $(on "$host" 'docker ps -q | wc -l') == 0 ]] || { echo "$host: a container runs"; exit 1; }
    [[ $(on "$host" 'cd ~/projects/spark-ds41f && git status --porcelain --untracked-files=no | wc -l') == 0 ]] || { echo "$host: the checkout is not clean"; exit 1; }
done
for host in "${hosts[@]}"; do on "$host" 'mkdir -p ~/weights-in-the-l2; cd ~/projects/spark-ds41f; [[ -s ~/weights-in-the-l2/found ]] || { git symbolic-ref -q --short HEAD || git rev-parse HEAD; } > ~/weights-in-the-l2/found'; done
back() {
    [[ ${beat:-} ]] && kill "$beat" 2>/dev/null
    for host in "${hosts[@]}"; do
        on "$host" 'cd ~/projects/spark-ds41f && git checkout -q "$(cat ~/weights-in-the-l2/found)" && rm ~/weights-in-the-l2/found; [[ -z $(docker ps -q) ]] && { rm -rf cache/weights-in-the-l2 2>/dev/null || sudo -n rm -rf cache/weights-in-the-l2; }
            echo "$(hostname): checkout back at $(git log --oneline -1), $(date -u +%T)"'
    done
}
trap back EXIT
while true; do for host in "${hosts[@]}"; do
    on "$host" '[[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *weights-in-the-l2* ]] && jq --arg t "$(date -u +%FT%TZ)" ".heartbeat=\$t" ~/spark-hold.json > ~/.l2-hold.new && mv ~/.l2-hold.new ~/spark-hold.json'
done; sleep 50; done & beat=$!
git fetch -q origin $branch && git checkout -q --detach FETCH_HEAD || exit 1
echo "at $(git log --oneline -1), $(date -u +%T)"
if (( ${#hosts[@]} > 1 )); then # every node on this commit
    bin/spark --cluster-config $here/dgx-ring-fill.json cluster sync --apply --revision "$(git rev-parse HEAD)" || exit 1
fi
for part in "${parts[@]}"; do
    named || exit 1
    $here/tools/dgx.sh "$part" "$work/runs/$(hostname)-$part"; echo "$part ended with $?, $(date -u +%T)"
done

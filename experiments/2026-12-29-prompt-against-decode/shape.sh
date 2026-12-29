#!/usr/bin/env bash
# The two builds of node.sh on two or four Sparks: does a continued turn answer the same from every starting point, and which build is nearer
# to every row through every layer? About 30 minutes. On the shape's first node:
#   shape.sh two       a direct pair (tp2-direct), with its node map in config/nodes-direct2.local.json
#   shape.sh four      the ring of four (tp4), with its node map in config/nodes-ring4.local.json
# Start a copy from outside the checkout, which changes. Every node needs a hold that names prompt-against-decode, no running container, a clean
# checkout, the r12 image and 24 GiB of free disk. It puts the checkouts on COMMIT (default: the branch) and afterwards back to what it found, and deletes
# its container and folders. Results: ~/prompt-against-decode/SHAPE-TIME; the last lines are nearer.py's.
set -uo pipefail
shape=${1:-} BASE=${BASE:-1a83e62e2bf} here=experiments/2026-12-29-prompt-against-decode name=spark-ds41f-turns
case $shape in two) map=config/nodes-direct2.local.json ;; four) map=config/nodes-ring4.local.json ;; *) sed -n 2,10p "$0"; exit 2 ;; esac
out=~/prompt-against-decode/$shape-$(date -u +%H%M); mkdir -p "$out"; cd ~/projects/spark-ds41f && [[ -f $map ]] || { echo "no $map in the checkout"; exit 1; }
say() { echo "$(date -u +%T) $*" | tee -a "$out/shape.log"; }
on() { ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" "$2"; }
git fetch -q origin exp/2026-12-29-prompt-against-decode; commit=$(git rev-parse "${COMMIT:-FETCH_HEAD}") && git cat-file -e "$BASE^{commit}" || exit 1
mapfile -t hosts < <(jq -r '.nodes[].management_ip' "$map")
for host in "${hosts[@]}"; do
    [[ $(on "$host" 'jq -r .holder ~/spark-hold.json 2> /dev/null') == *prompt-against-decode* ]] || { say "$host: the hold does not name this work"; exit 1; }
    [[ $(on "$host" 'docker ps -q | wc -l') == 0 ]] || { say "$host: a container runs"; exit 1; }
    [[ $(on "$host" 'cd ~/projects/spark-ds41f && git status --porcelain --untracked-files=no | wc -l') == 0 ]] || { say "$host: the checkout is not clean"; exit 1; }
done
found=(); for host in "${hosts[@]}"; do found+=("$(on "$host" 'cd ~/projects/spark-ds41f && { git symbolic-ref -q --short HEAD || git rev-parse HEAD; }')"); done
profile=$here/shape-$shape.json
back() {
    [[ -e $profile ]] && bin/spark --cluster-config $profile cluster stop --apply > "$out/stop.txt" 2>&1
    for i in "${!hosts[@]}"; do
        on "${hosts[i]}" "docker rm $name > /dev/null 2>&1; cd ~/projects/spark-ds41f && sudo -n rm -rf cache/prompt-against-decode; git checkout -q '${found[i]}'; echo \"\$(hostname): checkout back at \$(git log --oneline -1)\"" | tee -a "$out/shape.log"
    done
}
trap back EXIT
git checkout -q --detach "$commit" && bin/spark --cluster-config $profile cluster sync --apply --revision "$commit" > "$out/sync.txt" 2>&1 || { say "sync failed: $(tail -2 "$out/sync.txt")"; exit 1; }
for arm in before:$BASE after:$commit; do
    for host in "${hosts[@]}"; do
        on "$host" "cd ~/projects/spark-ds41f && d=cache/prompt-against-decode && sudo -n rm -rf \$d && mkdir -p \$d/kv && git archive ${arm#*:}:packages/spark_ds41 spark_ds41 | tar -x -C \$d" || { say "$host: no files of ${arm#*:}"; exit 1; }
    done
    bin/spark --cluster-config $profile cluster start --apply --replace --change-shape --unqualified-shape > "$out/start-${arm%%:*}.txt" 2>&1 || { say "${arm%%:*} did not start"; docker logs $name > "$out/engine.log" 2>&1; exit 1; }
    timeout 1200 python3 $here/turns.py http://127.0.0.1:8000 "$out/${arm%%:*}.json" > "$out/${arm%%:*}.txt" 2>&1
    say "$shape ${arm%%:*}: exit $?, $(tail -1 "$out/${arm%%:*}.txt")"
    docker logs --timestamps $name > "$out/engine-${arm%%:*}.log" 2>&1
    bin/spark --cluster-config $profile cluster stop --apply > "$out/stop.txt" 2>&1
done
python3 $here/nearer.py "$out/before.json" "$out/after.json" | tee "$out/nearer.txt"

#!/usr/bin/env bash
# Does a full context fit and is every next turn found with shared window blocks on several Sparks? About 12 minutes a shape. On the ring's head (dgx1):
#   ring.sh four            the ring of four, with a KV pool of 5,040 blocks, so that the long prompt sends every conversation to the drives
#   ring.sh three           the same on three neighbours of the ring (dgx4, dgx1, dgx2)
#   ring.sh served          only the questions (5 minutes), to the engine that runs on port 8000: for the build that goes out, with its own pool
# Start a copy from outside the checkout, which changes (README.md). Every node it uses needs a hold that names kv-memory-for-experts or shared-kv-blocks,
# no running container, 40 GiB of free disk beside the 16 it reserves, and a clean checkout. It puts the shared checkouts on COMMIT (default: the branch) and
# afterwards back to what it found, uses a container name of its own, and deletes that container and its folder for saved conversations.
# Results: ~/shared-kv-blocks/ring. The last line of result.txt is `ok` or says what is wrong.
set -uo pipefail
shape=${1:-} branch=${BRANCH:-exp/2026-12-28-shared-kv-blocks-no-memory} here=experiments/2026-12-28-shared-kv-blocks name=spark-ds41f-kv-blocks
work=~/shared-kv-blocks out=~/shared-kv-blocks/ring/$shape-$(date -u +%H%M)
say() { echo "$(date -u +%T) $*" | tee -a "$out/ring.log"; }
cd ~/projects/spark-ds41f || exit 1
case $shape in four) map=config/nodes-ring4.local.json ;; three) map=config/nodes-chain3.local.json ;; served) ;; *) sed -n 2,12p "$0"; exit 2 ;; esac
mkdir -p "$out"
git fetch -q origin $branch; commit=$(git rev-parse "${COMMIT:-FETCH_HEAD}") || exit 1
if [[ $shape == served ]]; then
    rm -rf $work/texts; mkdir -p $work/texts; git archive "$commit" $here/ring.py 'experiments/2026-1[01]*/README.md' | tar -x -C $work/texts
    cd $work/texts && python3 $here/ring.py http://127.0.0.1:8000 "$out/client.json" | tee "$out/result.txt"; rm -rf $work/texts; exit
fi
profile=$here/ring-$shape.json
mapfile -t hosts < <(jq -r '.nodes[].management_ip' $map)
on() { ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" "$2"; }
for host in "${hosts[@]}"; do
    [[ $(on "$host" 'jq -r .holder ~/spark-hold.json 2> /dev/null') =~ kv-memory-for-experts|shared-kv-blocks ]] || { say "$host: the hold does not name this work"; exit 1; }
    [[ $(on "$host" 'docker ps -q | wc -l') == 0 ]] || { say "$host: a container runs"; exit 1; }
    [[ $(on "$host" 'cd ~/projects/spark-ds41f && git status --porcelain --untracked-files=no | wc -l') == 0 ]] || { say "$host: the checkout is not clean"; exit 1; }
    (( $(on "$host" 'df --output=avail -BG ~ | tail -1 | tr -dc 0-9') >= 58 )) || { say "$host: less than 58 GiB of free disk"; exit 1; }
done
found=(); for host in "${hosts[@]}"; do found+=("$(on "$host" 'cd ~/projects/spark-ds41f && { git symbolic-ref -q --short HEAD || git rev-parse HEAD; }')"); done
back() {
    [[ -e $here/ring-$shape.json ]] && bin/spark --cluster-config $profile cluster stop --apply > "$out/stop.txt" 2>&1
    for i in "${!hosts[@]}"; do
        on "${hosts[i]}" "docker rm $name > /dev/null 2>&1; cd ~/projects/spark-ds41f && { rm -rf cache/shared-kv-blocks 2> /dev/null || sudo -n rm -rf cache/shared-kv-blocks; }; git checkout -q '${found[i]}'; echo \"\$(hostname): checkout back at \$(git log --oneline -1)\"" | tee -a "$out/ring.log"
    done
}
trap back EXIT
git checkout -q --detach "$commit" && bin/spark --cluster-config $profile cluster sync --apply --revision "$commit" > "$out/sync.txt" 2>&1 || { say "sync failed: $(tail -2 "$out/sync.txt")"; exit 1; }
for host in "${hosts[@]}"; do on "$host" 'cd ~/projects/spark-ds41f && mkdir -p cache/shared-kv-blocks/kv'; done
say "$shape at $(git log -1 --format='%h %s'), start"
bin/spark --cluster-config $profile cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1 || { say "no start: $(grep -m2 ERROR "$out/start.txt")"; docker logs $name > "$out/engine.log" 2>&1; exit 1; }
say "started"
timeout 720 python3 $here/ring.py http://127.0.0.1:8000 "$out/client.json" > "$out/result.txt" 2>&1
grep -E '^(RIGHT|WRONG|told|ok|NOT|[0-9]+ s|Trace)' "$out/result.txt" | tee -a "$out/ring.log"
for host in "${hosts[@]}"; do on "$host" "docker logs --timestamps $name 2>&1" > "$out/engine-$host.log"; done
grep -hE 'KV cache size|reempt|ERROR|Traceback' "$out"/engine-*.log | cut -c1-300 | sort | uniq -c | head -20 | tee -a "$out/ring.log"
say "$(tail -1 "$out/result.txt")"

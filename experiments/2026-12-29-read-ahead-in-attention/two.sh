#!/usr/bin/env bash
# two.sh DIRECTORY END   One boot of two Sparks, on dgx1 with dgx2 beside it: the read-ahead, about 15 minutes. END (HHMM, UTC): nothing runs after it.
#   ahead.py with the second node: prompts of 8,000 to 100,000 tokens with the variants of variants.patch in one engine. layers.py reads each node's log.
#   If the checkout has 2026-12-29-dispatch-before-wait, its ways.patch comes on top, its way of today holds during the prompts, and its ways.py runs after them.
# Both nodes need this commit in ~/read-ahead/repo, the r15-locked image, the packed Engram files and experts of two Sparks, 45 GiB of free disk, and a
# ~/spark-hold.json that names $HOLDER. Touches no container but its own and does not write the holds.
set -uo pipefail
here=experiments/2026-12-29-read-ahead-in-attention ways=experiments/2026-12-29-dispatch-before-wait name=spark-ds41f-ahead work=~/read-ahead main=~/projects/spark-ds41f
url=http://127.0.0.1:8000 peer=swank@dgx2-internal image=spark-ds41f:exp-candidate-91-r15-locked texts=917ff6c7bd0
out=$(realpath -m "${1:?DIRECTORY}") end=${2:?END}; mkdir -p "$out"; cd "$(dirname "$0")/../.." || exit 1
say() { echo "$(date -u +%T) $*" | tee -a "$out/boot.txt"; }
stop() { say "$*: nothing started"; exit 1; }
left() { echo $(( $(date -u -d "${end:0:2}:${end:2:2}" +%s) - $(date +%s) )); }
far() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 $peer "cd $PWD && $*"; }
both() { bash -c "$1" && far "$1"; }
[[ $(hostname) == dgx1 && $(far hostname) == dgx2 ]] || stop "this is not dgx1 with dgx2 beside it"
both "jq -r .holder ~/spark-hold.json 2> /dev/null | grep -qF '${HOLDER:?}'" || stop "a hold does not name this work"
both 'test -z "$(docker ps -q)"' || stop "a container runs"
both 'test $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) -gt 45' || stop "less than 45 GiB of a disk are free"
commit=$(git rev-parse HEAD); both "test \$(git rev-parse HEAD) = $commit && test -z \"\$(git status --porcelain)\"" || stop "a checkout is not clean at $commit"
[[ $(bash -c "ls $main/cache/spark-ds41f/engram-264-v1/*-tp2-rank0-*.packed | wc -l") == 2 && $(far "ls $main/cache/spark-ds41f/engram-264-v1/*-tp2-rank1-*.packed | wc -l") == 2 ]] || stop "Engram files of two Sparks are missing"
patches="$here/variants.patch"; [[ ! -e $ways/ways.patch ]] || patches="$ways/ways.patch $patches"
both "sudo -n rm -rf $work/arm $work/kv; mkdir -p $work/arm $work/kv config && git archive HEAD:packages/spark_ds41 | tar -x -C $work/arm && for p in $patches; do patch -s --no-backup-if-mismatch -p3 -d $work/arm < \$p || exit 1; done \
    && mkdir $work/arm/vllm && docker run --rm --network none --entrypoint tar $image -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C $work/arm/vllm \
    && patch -s -p1 -d $work/arm/vllm < \$(ls experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/0061-*.patch)" || stop "the package"
[[ $(cd $work/arm && find . -type f | sort | xargs sha256sum | sha256sum) == $(far "cd $work/arm && find . -type f | sort | xargs sha256sum | sha256sum") ]] || stop "the nodes have different packages"
nodes=config/nodes-two-spark.local.json; jq 'del(.nodes[].roce_gid_index)' $main/config/nodes-direct2.local.json > $nodes && scp -q -o BatchMode=yes $nodes $peer:"$PWD/$nodes" || stop "the node map"
sudo -n rm -rf $work/client; mkdir -p $work/client && git archive $texts docs | tar -x -C $work/client && cp $here/ahead.py $work/client/ || stop "the texts"
say "$(uname -r), $(git log -1 --format='%h %s'), patches: $patches"
both 'for i in $(seq 300); do [ $(awk "/MemAvailable/{print \$2}" /proc/meminfo) -gt $((110 * 1048576)) ] && exit 0; sleep 2; done; exit 1' || stop "less than 110 GiB available"
sample='while sleep 0.5; do echo "$(date -u +%T) $(awk "/MemAvailable/{print \$2}" /proc/meminfo)"; done'
bash -c "$sample" > "$out/available-0.txt" & sampler=$!
far "exec timeout 3600 bash -c '$sample'" > "$out/available-1.txt" & remote=$!
# Ends the engine on a node below 2 GiB, before the node goes down; the other node's engine then fails too.
guard="sudo -n python3 experiments/2026-12-28-pair-counts-by-row/guard.py --container $name 2 0"
$guard > "$out/guard-0.txt" 2>&1 & near_guard=$!
far "$guard" > "$out/guard-1.txt" 2>&1 & far_guard=$!
trap 'kill $sampler $remote 2> /dev/null' EXIT
spark() { bin/spark --cluster-config $here/two.json "$@"; }
if spark cluster start --apply --change-shape --unqualified-shape > "$out/start.txt" 2>&1; then
    say "ready"
    today() { docker exec -u 0 $name sh -c "echo $1 > /tmp/host-gap" && far "docker exec -u 0 $name sh -c 'echo $1 > /tmp/host-gap'"; }
    [[ $patches != *ways.patch* ]] || today today
    most=$(( $(left) - 120 )); [[ $patches != *ways.patch* ]] || most=$(( most > 1080 ? most - 600 : 480 ))  # the ten minutes of ways.py
    ( cd $work/client && timeout $(( most + 60 )) python3 ahead.py $url $name "$out/ahead.json" $most $peer ) 2>&1 | tee "$out/ahead.txt" & client=$!
    wait -n $client $near_guard $far_guard; kill -0 $client 2> /dev/null && say "an engine ended while the prompts ran" && kill $client
    if [[ $patches == *ways.patch* ]] && kill -0 $near_guard && kill -0 $far_guard && (( $(left) > 240 )); then
        timeout $(( $(left) - 60 )) python3 $ways/ways.py $url "$out/ways.json" $(( $(left) - 120 > 900 ? 900 : $(left) - 120 )) $name $peer:$name 2>&1 | tee "$out/ways.txt"
    fi
else
    say "the start failed: $(grep -m1 "ERROR\|FAIL\|refuse" "$out/start.txt" | cut -c1-400)"
fi
docker logs --timestamps $name > "$out/engine-0.log" 2>&1; far "docker logs --timestamps $name" > "$out/engine-1.log" 2>&1
spark cluster stop --apply --remove --parallel > "$out/stop.txt" 2>&1
sleep 1; both "sudo -n pkill -f '[g]uard.py --container $name'; true"
for n in 0 1; do
    python3 $here/layers.py "$out/engine-$n.log" > "$out/layers-$n.txt"
    say "node $n: errors $(grep -cE ' ERROR |Traceback' "$out/engine-$n.log"), lowest memory available $(sort -n -k2 "$out/available-$n.txt" | head -1 | awk '{printf "%.2f GiB at %s", $2 / 1048576, $1}'), $(tail -1 "$out/guard-$n.txt")"
done
both "sudo -n rm -rf $work/kv $work/arm"; both 'test -z "$(docker ps -q)"' || say "a container still runs"; say DONE

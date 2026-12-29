#!/usr/bin/env bash
# boot.sh DIRECTORY END   One boot of one Spark, about 20 minutes: the change without the copy and the read-ahead, each alone and both together, and both with the smaller scratch, in one engine.
#   END (HHMM, UTC): nothing runs after it.
# Runs in a checkout of its own at ~/copy-and-read-ahead/repo, and only while the holder in ~/spark-hold.json names $HOLDER and no container runs. It touches no
# container but its own and does not write the hold. Needs the r12 image, one Spark's packed Engram files and 30 GiB of free disk.
set -uo pipefail
here=experiments/2026-12-29-copy-and-read-ahead ahead=experiments/2026-12-29-read-ahead-in-attention
name=spark-ds41f-copy-ahead work=~/copy-and-read-ahead main=~/projects/spark-ds41f url=http://127.0.0.1:8000
texts=917ff6c7bd0  # the documents the long prompts take
out=$(realpath -m "${1:?DIRECTORY}") end=${2:?END}; mkdir -p "$out" $work/kv; cd "$(dirname "$0")/../.." || exit 1
say() { echo "$(date -u +%T) $*" | tee -a "$out/boot.txt"; }
left() { echo $(( $(date -u -d "${end:0:2}:${end:2:2}" +%s) - $(date +%s) )); }
[[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"${HOLDER:?}"* ]] || { say "the hold of this node does not name this work"; exit 1; }
[[ -z $(docker ps -q) ]] || { say "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
ls $main/cache/spark-ds41f/engram-*/*-tp1-rank0-*.packed > /dev/null || { say "one Spark's Engram files are missing"; exit 1; }
free=$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9); (( free > 45 )) || { say "only $free GiB of disk free"; exit 1; }
(( $(left) > 900 )) || { say "only $(left) s until $end"; exit 1; }
say "$(hostname), $(uname -r), $(git log -1 --format='%h %s'), $free GiB of disk free"
ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' \
    "$USER" "$(hostname)" "${ip:?this node is not in config/nodes.json}" > config/nodes-tp1.local.json
sudo -n rm -rf $work/arm $work/kv $work/client; mkdir -p $work/arm $work/kv $work/client
git archive HEAD:packages/spark_ds41 | tar -x -C $work/arm && patch -s -p3 -d $work/arm < $ahead/variants.patch && patch -s -p3 -d $work/arm < $here/copied.patch && mkdir $work/arm/vllm \
    && docker run --rm --network none --entrypoint tar spark-ds41f:exp-candidate-91-r12 -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C $work/arm/vllm \
    && patch -s -p1 -d $work/arm/vllm < experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/0061-*.patch && git archive $texts docs | tar -x -C $work/client \
    && cp $here/both.py $work/client/ || { say "preparing the files failed"; exit 1; }
spark() { bin/spark --cluster-config $here/boot.json "$@"; }
(while sleep 0.5; do echo "$(date -u +%T) $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; done > "$out/available.txt") & sampler=$!
trap 'kill $sampler 2> /dev/null' EXIT
ready=""
for n in 1 2; do  # the first start of new kernels compiles them beside the loaded model, and the memory guard may stop it
    until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 1; done
    spark cluster start --apply --replace --change-shape --unqualified-shape > "$out/start-$n.txt" 2>&1 && { ready=yes; break; }
    docker logs --timestamps $name > "$out/engine-start-$n.log" 2>&1
    say "start $n failed: $(grep -m1 "ERROR\|FAIL\|refuse" "$out/start-$n.txt" | cut -c1-400)"
done
if [[ -n $ready ]]; then
    say "ready. $(grep -h -m1 '^ *code:' "$out"/start-*.txt | tail -1)"
    if (( $(left) > 180 )); then
        ( cd $work/client && timeout $(( $(left) - 40 )) python3 both.py $url $name "$out/both.json" $(( $(left) - 60 )) ) 2>&1 | tee "$out/both.txt"
    fi
    docker logs --timestamps $name > "$out/engine.log" 2>&1; say "the engine still runs: $(docker ps -q --filter "name=^$name\$" | wc -l)"
    spark cluster stop --apply > "$out/stop.txt" 2>&1
    python3 $ahead/layers.py "$out/engine.log" > "$out/layers.txt"; grep -m30 "layers," "$out/layers.txt"
    say "slots without memory $(grep -c 'stay without memory' "$out/engine.log"), errors $(grep -cE ' ERROR |Traceback' "$out/engine.log"), io_uring_submit failed $(grep -c 'io_uring_submit failed' "$out/engine.log")"
fi
say "lowest memory available: $(sort -n -k2 "$out/available.txt" | head -1 | awk '{printf "%.2f GiB at %s", $2 / 1048576, $1}')"
docker rm $name > /dev/null 2>&1; sudo -n rm -rf $work/kv $work/arm; say DONE

#!/usr/bin/env bash
# boot.sh DIRECTORY END   One boot of one Spark, about 22 minutes: the read-ahead with the L2 marks taken off inside the stream. END (HHMM, UTC): nothing runs after it.
#   first the recorded prompts of 400 to 138,000 tokens, as in the common boot (2026-12-29-window-blocks-and-freed-memory), then ahead.py: the same prompts with the
#   variants of variants.patch in one engine. layers.py reads the log.
#   SET=more: the other variants and prompts of ahead.py, without the recorded prompts, about 19 minutes. COPY=1 as well, in a checkout with
#   2026-12-29-copy-and-read-ahead: its copied.patch on top, and one variant more.
#   PACKAGE=COMMIT: the package of that commit as it is, without variants.patch, and only the recorded prompts, about 8 minutes. For pairs with and without a change.
# Runs in a checkout of its own at ~/read-ahead/repo, and only while the holder in ~/spark-hold.json names $HOLDER and no container runs. It touches no
# container but its own and does not write the hold. Needs the r12 image, one Spark's packed Engram files and 30 GiB of free disk.
set -uo pipefail
here=experiments/2026-12-29-read-ahead-in-attention name=spark-ds41f-ahead work=~/read-ahead main=~/projects/spark-ds41f url=http://127.0.0.1:8000
clients=46cc49111f1 texts=917ff6c7bd0  # the client whose answers are recorded, and the documents its long prompts take
out=$(realpath -m "${1:?DIRECTORY}") end=${2:?END}; mkdir -p "$out" $work/kv; cd "$(dirname "$0")/../.." || exit 1
say() { echo "$(date -u +%T) $*" | tee -a "$out/boot.txt"; }
left() { echo $(( $(date -u -d "${end:0:2}:${end:2:2}" +%s) - $(date +%s) )); }
[[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"${HOLDER:?}"* ]] || { say "the hold of this node does not name this work"; exit 1; }
[[ -z $(docker ps -q) ]] || { say "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
ls $main/cache/spark-ds41f/engram-*/*-tp1-rank0-*.packed > /dev/null || { say "one Spark's Engram files are missing"; exit 1; }
free=$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9); (( free > 45 )) || { say "only $free GiB of disk free"; exit 1; }
say "$(hostname), $(uname -r), $(git log -1 --format='%h %s'), package ${PACKAGE:-HEAD with variants.patch}, $free GiB of disk free"
ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' \
    "$USER" "$(hostname)" "${ip:?this node is not in config/nodes.json}" > config/nodes-tp1.local.json
sudo -n rm -rf $work/arm $work/kv $work/client; mkdir -p $work/arm $work/kv $work/client
git archive ${PACKAGE:-HEAD}:packages/spark_ds41 | tar -x -C $work/arm && { [[ -n ${PACKAGE:-} ]] || cat $here/variants.patch ${COPY:+experiments/2026-12-29-copy-and-read-ahead/copied.patch} | patch -s --no-backup-if-mismatch -p3 -d $work/arm; } && mkdir $work/arm/vllm \
    && docker run --rm --network none --entrypoint tar spark-ds41f:exp-candidate-91-r12 -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C $work/arm/vllm \
    && patch -s -p1 -d $work/arm/vllm < experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/0061-*.patch && git archive $texts docs | tar -x -C $work/client || exit 1
for f in 2026-12-28-memory-for-experts/client.py 2026-12-28-one-spark-gains/same.py; do git show "$clients:experiments/$f" > $work/client/${f##*/} || exit 1; done
git show "$clients:experiments/2026-12-28-one-spark-gains/results/stack/base-2/client.json" > "$out/recorded.json" && cp $here/ahead.py $work/client/ || exit 1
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
    if [[ -z ${SET:-} ]]; then
        ( cd $work/client && timeout $(( $(left) > 90 ? $(left) - 60 : 10 )) python3 client.py $url "$out/client.json" mid,long,longer ) > "$out/client.txt" 2>&1
        say "recorded prompts: $(tail -2 "$out/client.txt" | xargs)"
        say "answers against the recorded ones: $(python3 $work/client/same.py "$out/recorded.json" "$out/client.json")"
    fi
    if [[ -z ${PACKAGE:-} ]] && (( $(left) > 180 )); then
        ( cd $work/client && timeout $(( $(left) - 40 )) python3 ahead.py $url $name "$out/ahead.json" $(( $(left) - 60 )) ) 2>&1 | tee "$out/ahead.txt"
    fi
    docker logs --timestamps $name > "$out/engine.log" 2>&1; say "the engine still runs: $(docker ps -q --filter "name=^$name\$" | wc -l)"
    spark cluster stop --apply > "$out/stop.txt" 2>&1
    [[ -n ${PACKAGE:-} ]] || { python3 $here/layers.py "$out/engine.log" > "$out/layers.txt"; tail -8 "$out/layers.txt"; }
    say "slots without memory $(grep -c 'stay without memory' "$out/engine.log"), errors $(grep -cE ' ERROR |Traceback' "$out/engine.log"), io_uring_submit failed $(grep -c 'io_uring_submit failed' "$out/engine.log")"
fi
say "lowest memory available: $(sort -n -k2 "$out/available.txt" | head -1 | awk '{printf "%.2f GiB at %s", $2 / 1048576, $1}')"
docker rm $name > /dev/null 2>&1; sudo -n rm -rf $work/kv $work/arm; say DONE

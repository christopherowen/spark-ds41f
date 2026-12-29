#!/usr/bin/env bash
# boot.sh base-N|pairs-N|slots-N COMMIT OUTDIR: one boot of dgx1 and dgx2, on dgx1 in the checkout that setup.sh made. About 20 minutes.
# COMMIT is whose spark_ds41 the arm runs: 60eac444d41 (candidate-91 r19) for `base`, 6f0afd828c3 for `pairs`, this branch's for `slots`. Both nodes' ~/spark-hold.json must name $HOLDER.
# Follows arm.sh of ../2026-12-29-two-spark-window and uses its client and samplers; then after.py unless AFTER=0. Stops its own engine at the end, and starts nothing else.
set -uo pipefail
name=$1 commit=$2 out=$(realpath -m "$3")/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-29-two-spark-memory-to-slots tools=experiments/2026-12-29-two-spark-window own=spark-ds41f-two-spark-slots peer=swank@dgx2-internal
profile=$here/${name%-*}.json
far() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$peer" "cd $PWD && $*"; }
both() { bash -c "$1" && far "$1"; }
stop() { echo "$name: $*: nothing started"; exit 1; }
[[ -e $profile && -e $tools/client.py && ! -e $out ]] || stop "no profile $profile, no $tools or $out is there from before"
both "grep -qF '${HOLDER:?}' ~/spark-hold.json" || stop "a hold does not name $HOLDER"
both 'test -z "$(docker ps -q)"' || stop "a container runs"
mkdir -p "$out"
both "rm -rf cache/two-spark-engine && mkdir -p cache/two-spark-engine && git archive $commit:packages/spark_ds41/spark_ds41 | tar -x -C cache/two-spark-engine" || stop "the package of $commit"
[[ -d cache/two-spark-source ]] || { mkdir -p cache/two-spark-source && git archive 5a3b86bea1e docs spark_ds41f scripts packages/spark_ds41 | tar -x -C cache/two-spark-source; } || stop "the text for the prompts"
# An engine that was stopped gives its memory back over some seconds; a start on top of it has taken nodes down.
both 'for i in $(seq 300); do [ $(awk "/MemAvailable/{print \$2}" /proc/meminfo) -gt $((110 * 1048576)) ] && exit 0; sleep 2; done; exit 1' || stop "less than 110 GiB available"
both 'sudo -n rm -f cache/two-spark-kv/kv_slots.bin' || stop "the list of saved conversations"
bash -c "python3 $tools/cpu_lists.py" > "$out/lists.txt" 2>&1 & lists=$!; far "python3 $tools/cpu_lists.py" > "$out/peer-lists.txt" 2>&1; wait $lists
{ date -u +%FT%TZ; echo "scripts $(git rev-parse HEAD), engine $commit, profile $profile"; echo "up since $(both "uptime -s" | tr '\n' ' ')"; cat "$out/lists.txt" "$out/peer-lists.txt"; } | tee "$out/summary.txt"
python3 $tools/sample.py "$out/head.samples" & sampler=$!
far "exec python3 $tools/sample.py /tmp/two-spark-slots.samples" & remote=$!
# Ends the engine on a node below 2.2 GiB, before the node goes down. The other node's engine then fails, and with it this boot.
guard="sudo -n python3 experiments/2026-12-28-pair-counts-by-row/guard.py --container $own 2.2 0"
$guard > "$out/head.guard" 2>&1 & near_guard=$!
far "$guard" > "$out/peer.guard" 2>&1 & far_guard=$!
bin/spark --cluster-config $profile cluster start --apply --change-shape --unqualified-shape > "$out/start.txt" 2>&1; code=$?
echo "start exit $code $(date -u +%T)" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    # The arm has to act on both nodes: the package's files and the sizes, as the engine got them.
    sum='find . -type f \( -name "*.py" -o -name "*.c" -o -name "*.h" \) | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16'
    fresh=$(mktemp -d); git archive "$commit:packages/spark_ds41/spark_ds41" | tar -x -C "$fresh"; want=$(cd "$fresh" && bash -c "$sum"); rm -rf "$fresh"
    sums="docker exec $own sh -c 'cd /usr/local/lib/python3.14/dist-packages/spark_ds41 && $sum'"
    sizes="docker inspect $own --format '{{json .Args}} {{json .Config.Cmd}}' | grep -oE '(global_slots|kv-cache-memory-bytes)[^0-9]{1,8}[0-9]+' | tr -dc 'a-z_0-9\n-' | sort -u | tr '\n' ' '"
    wanted=$(python3 -c 'import json, sys; x = json.load(open(sys.argv[1]))["set"]; print("global_slots%d kv-cache-memory-bytes%d " % (x["expert_offload"]["global_slots"], x["sizing"]["kv_cache_memory_bytes"]), end="")' $profile)
    for node in head peer; do
        if [[ $node == head ]]; then s=$(bash -c "$sums") t=$(bash -c "$sizes"); else s=$(far "$sums") t=$(far "$sizes"); fi
        echo "$node: $t" >> "$out/summary.txt"
        [[ $s == "$want" ]] || { echo "$node does not run the package of $commit"; code=1; }
        [[ $t == "$wanted" ]] || { echo "$node has the sizes '$t', not '$wanted'"; code=1; }
    done
fi
client() {  # client SECONDS OUTFILE COMMAND...: ends with the client, or with the engine of either node
    timeout "$1" "${@:3}" > "$2" 2>&1 & local pid=$!
    wait -n $pid $near_guard $far_guard
    kill $pid 2>/dev/null && echo "$name: an engine ended while the client ran" | tee -a "$out/summary.txt"
    wait $pid 2>/dev/null; cat "$2"; [[ $(tail -1 "$2") == ok ]]
}
[[ $code != 0 ]] || client 1200 "$out/client.txt" python3 $tools/client.py http://127.0.0.1:8000 cache/two-spark-source "$out/client.json" || code=1
[[ $code != 0 || ${AFTER:-1} == 0 ]] || client 900 "$out/after.txt" python3 $here/after.py http://127.0.0.1:8000 "$out/after.json" cache/two-spark-source || code=1
sleep 6; kill $sampler 2>/dev/null  # samples are written every 5 s
far "pkill -f '[t]wo-spark-slots.samples'"; wait $remote 2>/dev/null
scp -q -o BatchMode=yes "$peer:/tmp/two-spark-slots.samples" "$out/peer.samples"; far "rm -f /tmp/two-spark-slots.samples"
docker logs --timestamps $own > "$out/head.log" 2>&1; far "docker logs --timestamps $own" > "$out/peer.log" 2>&1
grep -hE "startup complete|memory_breakdown|host copies of GPU programs|position table|Graph capturing|Traceback|ERROR|ValueError" "$out/head.log" "$out/peer.log" | cut -c1-420 | tail -40 >> "$out/summary.txt"
bin/spark --cluster-config $profile cluster stop --apply --remove --parallel > "$out/stop.txt" 2>&1
sleep 1; both "sudo -n pkill -f '[g]uard.py --container $own'; true"; wait $far_guard 2>/dev/null  # they still wait if the engine did not start
head -3 "$out/head.guard" "$out/peer.guard" >> "$out/summary.txt"
python3 $here/start.py "$out" 2>&1 | tee -a "$out/summary.txt"
python3 $tools/memory.py "$out" > "$out/memory.txt" 2>&1
if [[ -e $out/after.json ]]; then
mkdir "$out/after"; for f in head.samples peer.samples; do ln -s ../$f "$out/after/$f"; done; ln -s ../after.json "$out/after/client.json"
python3 $tools/memory.py "$out/after" > "$out/memory-after.txt" 2>&1; cat "$out/memory-after.txt"
fi
echo "boot $name done $(date -u +%T), exit $code" | tee -a "$out/summary.txt"
exit $code

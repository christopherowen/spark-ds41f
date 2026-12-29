#!/usr/bin/env bash
# One boot of both nodes, on dgx1 in the checkout: arm.sh NAME-NUMBER COMMIT OUTDIR   (NAME: base, proven, all, no-pairs, no-plan, no-lock, plan, seven, pairs, chunk16k or chunk32k, the profile of that name)
# CLIENT_GROUPS is client.py's fourth argument.
# Puts that commit's spark_ds41 over the image's on both nodes, starts the engine, runs client.py, keeps both logs and stops the engine.
set -uo pipefail
name=$1 commit=$2 out=$(realpath -m "$3")/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-29-two-spark-window own=spark-ds41f-two-spark-window peer=swank@dgx2-internal
profile=$here/${name%-*}.json
far() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$peer" "cd $PWD && $*"; }
both() { bash -c "$1" && far "$1"; }
stop() { echo "$name: $*: nothing started"; exit 1; }
mkdir -p "$out"; [[ -e $profile ]] || stop "no profile $profile"
both 'test -z "$(docker ps -q)"' || stop "a container runs"
both "rm -rf cache/two-spark-engine && mkdir -p cache/two-spark-engine && git archive $commit:packages/spark_ds41/spark_ds41 | tar -x -C cache/two-spark-engine" || stop "the package of $commit"
# Round four and later import two tokenizer files of vLLM patch 0061, which the test image does not have. The patch is that commit's own.
if [[ $name == plan-* || $name == seven-* || $name == pairs-* || $name == chunk* ]]; then
    both "rm -rf cache/two-spark-tokenizers && mkdir -p cache/two-spark-tokenizers && docker run --rm --network none --entrypoint tar spark-ds41f:exp-candidate-91-r15-locked -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C cache/two-spark-tokenizers \
        && git show $commit:experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/0061-Share-the-vocabulary-between-copies-of-a-tokenizer.patch | patch -s -p1 -d cache/two-spark-tokenizers" || stop "the tokenizer files of vLLM patch 0061"
fi
[[ -d cache/two-spark-source ]] || { mkdir -p cache/two-spark-source && git archive 5a3b86bea1e docs spark_ds41f scripts packages/spark_ds41 | tar -x -C cache/two-spark-source; } || stop "the text for the prompts"
# An engine that was stopped gives its memory back over some seconds; a start on top of it has taken nodes down.
both 'for i in $(seq 300); do [ $(awk "/MemAvailable/{print \$2}" /proc/meminfo) -gt $((110 * 1048576)) ] && exit 0; sleep 2; done; exit 1' || stop "less than 110 GiB available"
both 'sudo -n rm -f cache/two-spark-kv/kv_slots.bin' || stop "the list of saved conversations"  # every boot begins without any; --empty-kv-cache does not know this mount
# Nor on the free memory that still waits on the CPUs' own lists: on one Spark such a start was ended by the memory guard. Notes it and goes on after five minutes.
bash -c "python3 $here/cpu_lists.py" > "$out/lists.txt" 2>&1 & lists=$!; far "python3 $here/cpu_lists.py" > "$out/peer-lists.txt" 2>&1; wait $lists
drive='sudo -n nvme smart-log /dev/nvme0 2>/dev/null | grep -iE "^temperature|Thermal Management" | tr -s " \t" " " | tr "\n" ";"; echo'
{ date -u +%FT%TZ; echo "scripts $(git rev-parse HEAD), engine $commit, profile $profile"; cat "$out/lists.txt" "$out/peer-lists.txt"; bash -c "$drive"; far "$drive"; } | tee "$out/summary.txt"
python3 $here/sample.py "$out/head.samples" & sampler=$!
far "exec python3 $here/sample.py /tmp/two-spark-window.samples" & remote=$!
# Ends the engine on a node below 2 GiB, before the node goes down. The other node's engine then fails, and with it this boot and the window.
guard="sudo -n python3 experiments/2026-12-28-pair-counts-by-row/guard.py --container $own 2 0"
$guard > "$out/head.guard" 2>&1 & near_guard=$!
far "$guard" > "$out/peer.guard" 2>&1 & far_guard=$!
bin/spark --cluster-config $profile cluster start --apply --change-shape --unqualified-shape > "$out/start.txt" 2>&1; code=$?
echo "start exit $code $(date -u +%T)" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    guarded() { grep -q watching "$out/head.guard" && grep -q watching "$out/peer.guard"; }
    for _ in $(seq 20); do guarded && break; sleep 1; done
    guarded || { echo "a node has no memory guard"; code=1; }
    # The arm has to act on both nodes: the package's files and the two settings, as the engine got them.
    files="spec_decode/adaptive_verification.py expert_slots/cache.py expert_slots/_reader.c tilelang/moe.py model/model_state.py"
    want=$(for f in $files; do git show "$commit:packages/spark_ds41/spark_ds41/$f" | sha256sum | cut -c1-16; done | tr '\n' ' ')
    sums="docker exec $own sh -c 'cd /usr/local/lib/python3.14/dist-packages/spark_ds41 && sha256sum $files' | cut -c1-16 | tr '\n' ' '"
    settings="docker inspect $own --format '{{json .Args}} {{json .Config.Cmd}}' | grep -oE '(pair_eviction|prefill_next_use|prefill_scratch_in_slots)[^a-z]{1,6}(true|false)' | tr -dc 'a-z_\n' | sort -u | tr '\n' ' '"
    rows="docker inspect $own --format '{{json .Args}} {{json .Config.Cmd}}' | grep -oE 'max-num-batched-tokens[^0-9]{1,6}[0-9]+' | tr -dc '0-9\n' | sort -u | tr '\n' ' '"
    wanted=$(python3 -c 'import sys, spark_ds41f
x = spark_ds41f.read_cluster(sys.argv[1]); x = x.get("expert_offload") or x["set"]["expert_offload"]
print("".join(f"{k}{str(x[k]).lower()} " for k in ("pair_eviction", "prefill_next_use", "prefill_scratch_in_slots") if k in x), end="")' $profile)
    [[ $profile == *chunk32k.json ]] && chunk="32816 " || chunk="16432 "
    for node in head peer; do
        if [[ $node == head ]]; then s=$(bash -c "$sums") t=$(bash -c "$settings") r=$(bash -c "$rows"); else s=$(far "$sums") t=$(far "$settings") r=$(far "$rows"); fi
        echo "$node: ${t:-no pair_eviction, no prefill_next_use}, steps of up to $r rows" >> "$out/summary.txt"
        [[ $s == "$want" ]] || { echo "$node does not run the package of $commit"; code=1; }
        [[ $r == "$chunk" ]] || { echo "$node takes steps of '$r' rows, not '$chunk'"; code=1; }
        [[ $t == "$wanted" ]] || { echo "$node has the settings '$t', not '$wanted'"; code=1; }
        locks="sudo -n python3 $here/locked.py $own"
        if [[ $node == head ]]; then l=$(bash -c "$locks" 2>&1); else l=$(far "$locks" 2>&1); fi || [[ $name == no-lock-* ]] || { echo "$node: no locked host memory"; code=1; }
        echo "$node: $l" | tail -1 >> "$out/summary.txt"
    done
fi
if [[ $code == 0 ]]; then
    timeout 1200 python3 $here/client.py http://127.0.0.1:8000 cache/two-spark-source "$out/client.json" ${CLIENT_GROUPS:-} > "$out/client.txt" 2>&1 & client=$!
    # A guard ends with the engine that it watches. The other engine may then wait for ever, so the client does not.
    wait -n $client $near_guard $far_guard
    kill $client 2>/dev/null && echo "$name: an engine ended while the client ran" | tee -a "$out/summary.txt"
    wait $client 2>/dev/null; cat "$out/client.txt"
fi
sleep 6; kill $sampler 2>/dev/null  # samples are written every 5 s
far "pkill -f '[t]wo-spark-window.samples'"; wait $remote 2>/dev/null
scp -q -o BatchMode=yes "$peer:/tmp/two-spark-window.samples" "$out/peer.samples"; far "rm -f /tmp/two-spark-window.samples"
# RISING: once, after everything that is timed and after its samples are closed, prompts of rising length, with the state of both nodes' memory. Its answers and
# its memory are not part of the boot's result. An engine that ends here is a result of this test, not a failed boot: both are stopped as usual, and the next
# boot waits until 110 GiB are available on each node.
if [[ -n ${RISING:-} && $code == 0 && $(tail -1 "$out/client.txt") == ok ]]; then
    mkdir -p "$out/rising"
    python3 $here/state.py "$out/rising/head.state" & state=$!
    far "exec python3 $here/state.py /tmp/two-spark-window.state" & remote=$!
    timeout 300 $here/rising.sh "$out/rising" > "$out/rising/client.txt" 2>&1 & client=$!
    wait -n $client $near_guard $far_guard
    kill $client 2>/dev/null && echo "$name: an engine ended in the prompts of rising length" | tee -a "$out/summary.txt"
    wait $client 2>/dev/null; sleep 1; kill $state 2>/dev/null
    far "pkill -f '[t]wo-spark-window.state'"; wait $remote 2>/dev/null
    scp -q -o BatchMode=yes "$peer:/tmp/two-spark-window.state" "$out/rising/peer.state"; far "rm -f /tmp/two-spark-window.state"
    echo "prompts of rising length: $(tail -1 "$out/rising/client.txt")" | tee -a "$out/summary.txt"
fi
docker logs --timestamps $own > "$out/head.log" 2>&1; far "docker logs --timestamps $own" > "$out/peer.log" 2>&1
grep -hE "startup complete|memory_breakdown|global_slots|Traceback|ERROR|ValueError" "$out/head.log" "$out/peer.log" | cut -c1-420 | tail -40 >> "$out/summary.txt"
bin/spark --cluster-config $profile cluster stop --apply --remove --parallel > "$out/stop.txt" 2>&1
sleep 1; both "sudo -n pkill -f '[g]uard.py --container $own'; true"; wait $far_guard 2>/dev/null  # they still wait if the engine did not start
head -3 "$out/head.guard" "$out/peer.guard" >> "$out/summary.txt"
python3 $here/memory.py "$out" > "$out/memory.txt" 2>&1; tail -1 "$out/memory.txt" | tee -a "$out/summary.txt"
{ bash -c "$drive"; far "$drive"; } >> "$out/summary.txt"
echo "arm $name done $(date -u +%T), client $(tail -1 "$out/client.txt" 2>/dev/null)" | tee -a "$out/summary.txt"
[[ $code == 0 && $(tail -1 "$out/client.txt" 2>/dev/null) == ok ]]

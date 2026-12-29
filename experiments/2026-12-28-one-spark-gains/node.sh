#!/usr/bin/env bash
# The whole set of one-Spark gains against candidate-91 r13, with 64 KiB pages, on one node.
#   node.sh all                                             tests, then boots: without, a short one that sizes the slots, with, with, without
#   node.sh boot NAME COMMIT SLOTS PROMPT_SLOTS GROUPS       one more boot with the spark_ds41 of COMMIT
#   SET=COMMIT node.sh first SLOTS PROMPT_SLOTS             three short boots of the checked-out COMMIT: the first requests after a start, each time
#                                                           without the checkpoint's pages in the page cache; the third with long prompts too
#   SET=.. BASE=.. OUT=DIR node.sh pair SLOTS PROMPT_SLOTS GROUPS  one build against another: short boots of both with the prompts that leave the least memory, then without, with, with, without;
#                                                           without has 5,640 slots, 526 of them for prompts
# HOLDER and CLIENT replace the name in the hold and the client. TRACE=DIR in the environment loads DIR/host_copies.so into the engine (trace.sh). TENSORS=1 lists the engine's GPU tensors after the last request. KV_BYTES sets the KV cache's memory. How to start it: README.md. Needs the r12 image, the packed Engram files for one Spark and 60 GiB of free disk. Runs only while the holder in
# ~/spark-hold.json names "memory for experts"; it writes neither the hold nor its heartbeat, uses a container name of its own (spark-ds41f-gains) and never
# touches another container. Stops at the first test that fails only with the set, the first boot that fails, the first answer of the normal model that
# differs, and before a boot that finds less than 40 GiB of free disk. The same command goes on after a stop: a boot that ended well is not repeated.
# Results: ~/one-spark-gains/out. The engine's 16 GB for saved conversations are deleted whenever the script ends.
set -uo pipefail
SET=${SET:-2c5b6873489} BASE=${BASE:-c08cf507ade} PROMPTS=917ff6c7bd0  # the set; r13; the documents whose text the long prompts of 2026-12-28 on sp6 took
export IMAGE=spark-ds41f:exp-candidate-91-r12
main=~/projects/spark-ds41f work=~/one-spark-gains repo=~/one-spark-gains/repo out=${OUT:-$HOME/one-spark-gains/out} name=spark-ds41f-gains
here=experiments/2026-12-28-one-spark-gains tools=experiments/2026-12-28-memory-for-experts patches=experiments/2026-12-27-candidate-91/vllm-shared-vocabulary
mkdir -p "$out" $work/kv $work/arm
say() { echo "$(date -u +%T) $*" | tee -a "$out/node.log"; }
stop() { say "STOPPED: $*"; exit 1; }
free_disk() { df --output=avail -BG ~ | tail -1 | tr -dc 0-9; }
ready() {
    [[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"${HOLDER:-memory for experts}"* ]] || stop "the hold of this node does not name this work"
    [[ -z $(docker ps -q) ]] || stop "a container runs on this node: $(docker ps --format '{{.Names}}' | xargs)"
    (( $(free_disk) >= $1 )) || stop "$(free_disk) GiB of free disk, $1 needed"
}
sampler=
finish() { [[ $sampler ]] && kill "$sampler" 2> /dev/null; [[ -z $(docker ps -q --filter "name=^$name\$") ]] && sudo -n rm -f $work/kv/kv_ring_r0.bin $work/kv/kv_slots.bin; }
trap finish EXIT
drive() { sudo -n nvme smart-log /dev/nvme0 2> /dev/null | grep -E "^temperature|Thermal Management" | tr -s ' \t' ' ' | xargs -d '\n' echo "drive $1:"; }
until_free() { until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done; }

setup() {
    ready 60
    docker image inspect "$IMAGE" > /dev/null 2>&1 || stop "no image $IMAGE"
    for layer in 1 14; do ls $main/cache/spark-ds41f/engram-*/engram-layer$layer-tp1-rank0*.packed > /dev/null 2>&1 || stop "no packed Engram file of layer $layer for one Spark"; done
    cd $repo || exit 1
    local commit; for commit in $SET $BASE $PROMPTS; do git cat-file -e "$commit^{commit}" || stop "no commit $commit"; done
    git diff --quiet $SET HEAD -- packages || stop "the package of this checkout is not that of $SET"
    local ip; ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
    printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' \
        "$USER" "$(hostname)" "${ip:?this node is not in config/nodes.json}" > config/nodes-tp1.local.json
    rm -rf $work/prompts $work/vllm-plain $work/vllm-patched; mkdir -p $work/prompts $work/vllm-plain
    git archive $PROMPTS docs | tar -x -C $work/prompts || stop "prompts"
    docker run --rm --network none --entrypoint tar "$IMAGE" -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C $work/vllm-plain || stop "the image's tokenizers"
    cp -r $work/vllm-plain $work/vllm-patched
    local change; for change in $patches/*.patch; do patch -s -p1 -d $work/vllm-patched < "$change" || stop "$change does not apply to the image"; done
    say "$(hostname), $(uname -r), $(git log -1 --format='%h %s')"
}

drop_checkpoint() {
    python3 -c 'import os, sys
for path in sys.argv[1:]:
    fd = os.open(path, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)' \
        ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*/*.safetensors
}

unpack() {  # unpack COMMIT: what the boot's containers mount
    rm -rf $work/arm; mkdir -p $work/arm
    git archive "$1:packages/spark_ds41" spark_ds41 | tar -x -C $work/arm || stop "unpacking $1"
    # The patched tokenizer files go with the commits that hold their patch.
    if git cat-file -e "$1:$patches" 2> /dev/null || git cat-file -e "$1:$tools/vllm" 2> /dev/null; then cp -r $work/vllm-patched $work/arm/vllm; else cp -r $work/vllm-plain $work/arm/vllm; fi
}

profile() {  # profile SLOTS PROMPT_SLOTS
    # The r12 image has the 60 vLLM patches before the tokenizers' one, whose two files are mounted.
    jq --argjson s "$1" --argjson p "$2" '.set.expert_offload = {global_slots: $s, prefill_memory_slots: $p}
        | .set.upstreams_config = "'$here'/r12.lock.json"
        | .set.container.expected_labels += {"local.spark-ds41f.vllm.tree": "61694c53d044b9605394ff9f247eabb2a3bc55aa", "local.spark-ds41f.vllm.patch-head": "7c879988ab981412dbab7c0bc4cb167dba9db762"}
        | if env.KV_BYTES then .set.sizing.kv_cache_memory_bytes = (env.KV_BYTES | tonumber) else . end
        | if env.TRACE then .set.container.mounts += [[env.TRACE, "/trace", "rw"]]
            | .set.environment = {LD_PRELOAD: "/trace/host_copies.so", HOST_COPIES_OUT: "/trace/host_copies"} else . end
        | if env.TENSORS then .set.container.mounts += [["{home}/one-spark-gains/memory", "/cache/memory", "rw"]]
            + [("tensor_list.py", "tensor_list.pth") | ["{home}/one-spark-gains/repo/'$tools'/" + ., "/usr/local/lib/python3.14/dist-packages/" + ., "ro"]] else . end' $here/boot.json > $here/boot.local.json
}

start() { bin/spark --cluster-config $here/boot.local.json cluster start --apply --replace --change-shape --unqualified-shape > "$1" 2>&1; }

boot() {  # boot NAME COMMIT SLOTS PROMPT_SLOTS GROUPS
    local dir=$out/$1 began code n=1
    grep -qx ok "$dir/client.txt" 2> /dev/null && return
    ready 40
    while [[ -e $out/$1.failed-$n ]]; do (( n++ )); done
    [[ -e $dir ]] && mv "$dir" "$out/$1.failed-$n"
    mkdir -p "$dir"
    sudo -n rm -f $work/kv/kv_slots.bin
    [[ ${TENSORS:-} ]] && { sudo -n rm -rf $work/memory; mkdir -p $work/memory; }
    unpack "$2"; profile "$3" "$4"; until_free
    { date -u +%FT%TZ; echo "spark_ds41 of $2, $3 slots, $4 of them for prompts"; drive before; } > "$dir/summary.txt"
    began=$(date +%s)
    ( while sleep 0.5; do echo "$(date +%s) $(awk '/MemAvailable/{print $2}' /proc/meminfo) $(awk '/^pgfault/{print $2}' /proc/vmstat) $(awk '/^ +count:/{n += $2} END {print n * '$(( $(getconf PAGESIZE) / 1024 ))'}' /proc/zoneinfo)"; done > "$dir/available.txt" ) & sampler=$!
    start "$dir/start.txt"; code=$?
    if [[ $code != 0 ]]; then  # the first start of new kernels compiles them beside the loaded model, and the memory guard may stop it
        docker logs --timestamps $name > "$dir/engine-first-start.log" 2>&1
        say "$1: the first start failed ($(grep -m1 ERROR "$dir/start.txt" | cut -c1-200)), trying once more"
        until_free; began=$(date +%s); start "$dir/start-2.txt"; code=$?
    fi
    local ready_at; ready_at=$(date +%s)
    echo "start exit $code after $(( ready_at - began )) s" >> "$dir/summary.txt"
    if [[ $code == 0 ]]; then
        docker exec -i $name python3 - /usr/local/lib/python3.14/dist-packages/spark_ds41 < $here/readers.py 2>&1 | tee "$dir/readers.txt" >> "$dir/summary.txt"
        sudo -n python3 $tools/breakdown.py > "$dir/memory-start.txt" 2>&1
        ( cd $work/prompts && timeout 1700 python3 $repo/${CLIENT:-$tools/client.py} http://127.0.0.1:8000 "$dir/client.json" "$5" ) > "$dir/client.txt" 2>&1
        sudo -n python3 $tools/breakdown.py > "$dir/memory-end.txt" 2>&1
        if [[ ${TENSORS:-} ]]; then touch $work/memory/list-tensors; sleep 40; cp $work/memory/tensors-*.txt "$dir/"; fi
    fi
    kill $sampler 2> /dev/null; sampler=
    docker logs --timestamps $name > "$dir/engine.log" 2>&1
    # Before the engine's first line the launcher takes nearly all free memory for a moment to join small free pieces.
    began=$(date -d "$(head -1 "$dir/engine.log" | cut -d' ' -f1)" +%s)
    awk -v b="$began" -v r="$ready_at" '$1 >= b { k = $1 < r ? "starting" : "serving"; if (!(k in m) || $2 < m[k]) { m[k] = $2; c[k] = $4 } if (!(k in t) || $2 + $4 < t[k]) t[k] = $2 + $4 }
        END { for (k in m) printf "lowest MemAvailable while %s: %.2f GiB, on the CPUs\047 lists then %.2f, lowest sum %.2f\n", k, m[k] / 1048576, c[k] / 1048576, t[k] / 1048576 }' "$dir/available.txt" >> "$dir/summary.txt"
    drive after >> "$dir/summary.txt"
    grep -E "stay without memory|reempt" "$dir/engine.log" | cut -c1-300 | tail -5 >> "$dir/summary.txt"
    grep -E "Graph capturing|init engine|startup complete|memory_breakdown|global_slots|carve-?out" "$dir/engine.log" | cut -c1-600 | tail -16 >> "$dir/summary.txt"
    bin/spark --cluster-config $here/boot.local.json cluster stop --apply > "$dir/stop.txt" 2>&1
    say "$1: $(grep -hE '^start exit|lowest MemAvailable while|ABI' "$dir/summary.txt" | sed 's# /cache.*##' | tr '\n' ';') client $(tail -1 "$dir/client.txt" 2> /dev/null); $(grep -c "stay without memory" "$dir/engine.log") times slots stayed without memory"
    grep -qx ok "$dir/client.txt" 2> /dev/null || stop "boot $1 failed, see $1/"
    # The same prompts on sp6, 4 KiB pages and r10: told, not judged.
    say "$1 against sp6's r10: $(python3 $here/same.py $tools/results/base-1.json "$dir/client.json")"
    [[ $1 == base-1 || ! -e $out/base-1/client.json ]] && return
    say "$1 against base-1: $(python3 $here/same.py "$out/base-1/client.json" "$dir/client.json")"
    python3 $here/same.py "$out/base-1/client.json" "$dir/client.json" > /dev/null || stop "answers of $1 differ from base-1's"
}

setup
if [[ ${1:-} == pair ]]; then
    # Short boots first: they compile what is new, and show the memory left before the timed ones.
    boot base-0 $BASE 5640 526 warm,longer,edge; boot set-0 $SET "$2" "$3" warm,longer,edge
    boot base-1 $BASE 5640 526 "$4"; boot set-1 $SET "$2" "$3" "$4"; boot set-2 $SET "$2" "$3" "$4"; boot base-2 $BASE 5640 526 "$4"
    say "PAIR DONE"; exit
fi
if [[ ${1:-} == boot ]]; then shift; boot "$@"; exit; fi
if [[ ${1:-} == first ]]; then
    for n in 1 2 3; do
        until_free; drop_checkpoint
        boot "first-$n" "$SET" "$2" "$3" "$( (( n == 3 )) && echo warm,mid,longer || echo warm)"
        # The first request of slots-1 stopped for 19 s: tell the longest stretch of page faults and each first request's speed.
        say "first-$n: $(python3 $here/first.py "$out/first-$n")"
    done
    say "FIRST DONE"; exit
fi
[[ ${1:-} == all ]] || { sed -n 2,12p "$0"; exit 2; }

if [[ ! -e $out/tests-passed ]]; then
    profile 5640 526; unpack $SET
    bin/spark --cluster-config $here/boot.local.json cluster start --replace --change-shape --unqualified-shape > "$out/plan.txt" 2>&1
    grep -q "^preflight: clean" "$out/plan.txt" || stop "the start would be refused: $(grep -E 'ERROR|refuse' "$out/plan.txt" | head -3 | tr '\n' ' ')"
    for commit in $BASE $SET; do
        unpack $commit; mkdir -p $work/jit
        docker run --rm --network none -v $work/arm/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro -v $repo/$here/readers.py:/readers.py:ro \
            -v $work/jit:/cache -e XDG_CACHE_HOME=/cache/xdg -e PYTHONDONTWRITEBYTECODE=1 --entrypoint python3 "$IMAGE" /readers.py /usr/local/lib/python3.14/dist-packages/spark_ds41 build > "$out/readers-$commit.txt" 2>&1 || stop "the readers of $commit do not build, see readers-$commit.txt"
        say "readers of $commit: $(grep ABI "$out/readers-$commit.txt" | sed 's# /.*##' | tr '\n' ' ')"
    done
    files=$(cd packages/spark_ds41 && ls tests/test_prompt_memory.py tests/test_native_reader_failures.py tests/test_expert_guess.py tests/kernels/moe/test_*.py \
        tests/kernels/test_deepseek_v41_engram_rows.py tests/kernels/test_deepseek_v41_engram_host_placement.py tests/kernels/test_deepseek_v41_tilelang_embedding.py \
        tests/kernels/test_deepseek_v41_tilelang_rope.py tests/models/test_deepseek_v4_1_engram.py tests/models/test_deepseek_v4_1_attention.py tests/models/test_deepseek_v4_1_prepare.py \
        tests/models/test_prefill_memory_decoupling.py tests/models/deepseek_v4_1/test_*.py tests/model_executor/model_loader/test_*.py tests/v1/worker/test_*.py \
        tests/v1/worker/gpu/test_*.py tests/tokenizers_/test_deepseek_v41_renderer_pool.py) || stop "a test file is missing"
    $here/tests.sh "$out/tests" $SET $BASE $files > "$out/tests.log" 2>&1; code=$?
    say "tests: $(tail -1 "$out/tests.log"); renderer pool: $(grep renderer_pool "$out/tests/tests.txt" | head -1 | cut -d' ' -f4-); $(grep -c 'fails in the base too' "$out/tests/tests.txt") files fail in the base too"
    [[ $code == 0 ]] || stop "$(grep -h 'FAILS ONLY' "$out/tests/tests.txt" | head -5 | tr '\n' ' ')"
    touch "$out/tests-passed"
fi

all=straight,lite,four,mid,long,longer
boot base-1 $BASE 5640 526 $all
boot sizing $SET 5640 526 mid,longer
if [[ ! -s $out/slots ]]; then
    say "$(python3 $tools/size_slots.py "$out" 2>&1 | tail -1)"
    jq -er '.set.expert_offload | "\(.global_slots) \(.prefill_memory_slots)"' $tools/slots-64k.local.json > "$out/slots" || stop "no room for more slots"
fi
read -r slots prompt_slots < "$out/slots"
boot slots-1 $SET "$slots" "$prompt_slots" $all
boot slots-2 $SET "$slots" "$prompt_slots" $all
boot base-2 $BASE 5640 526 $all
python3 $tools/compare.py "$out" > "$out/compare.txt"; cat "$out/compare.txt"
docker rm $name > /dev/null
sudo -n rm -rf $work/jit $work/kv $work/arm $work/tests
say "ALL DONE"

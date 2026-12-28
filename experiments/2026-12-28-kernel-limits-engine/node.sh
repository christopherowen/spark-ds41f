#!/usr/bin/env bash
# The expert tiles, attention limits and small kernels of 2026-12-28-kernel-limits-by-shape in the one-Spark engine, on one node with 64 KiB pages.
#   node.sh tests   unit tests in the r12 image, 10 to 15 min, no engine      node.sh boots   four boots: without, with, with, without; about 60 min
#   node.sh all     both; tests that passed for this commit are not repeated
# Runs only while the holder in ~/spark-hold.json names "kernel-limits"; writes neither the hold nor its heartbeat; uses a container name of its own and
# never touches another container. Stops at a test that fails only with the change, a boot that fails twice, an answer that differs from the first boot's,
# and before a boot that finds less than 40 GiB of free disk. The same command goes on after a stop: a boot that ended well is not repeated.
# Results: ~/kernel-limits-engine/out. The engine's 16 GB for saved conversations are deleted whenever the script ends.
set -uo pipefail
BASE=22cf6915478 PROMPTS=917ff6c7bd0  # exp/2026-12-28-one-spark-gains; the documents whose text the prompts take
export IMAGE=spark-ds41f:exp-candidate-91-r12
main=~/projects/spark-ds41f work=~/kernel-limits-engine repo=~/kernel-limits-engine/repo out=~/kernel-limits-engine/out name=spark-ds41f-kernel-limits
here=experiments/2026-12-28-kernel-limits-engine memory=experiments/2026-12-28-memory-for-experts
mkdir -p "$out" $work/kv $work/arm
cd $repo || exit 1
WITH=$(git rev-parse --short=11 HEAD)
say() { echo "$(date -u +%T) $*" | tee -a "$out/node.log"; }
stop() { say "STOPPED: $*"; exit 1; }
free_disk() { df --output=avail -BG ~ | tail -1 | tr -dc 0-9; }
ready() {
    [[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *kernel-limits* ]] || stop "the hold of this node does not name this work"
    [[ -z $(docker ps -q) ]] || stop "a container runs on this node: $(docker ps --format '{{.Names}}' | xargs)"
    (( $(free_disk) >= $1 )) || stop "$(free_disk) GiB of free disk, $1 needed"
}
sampler=
finish() { [[ $sampler ]] && kill "$sampler" 2> /dev/null; [[ -z $(docker ps -q --filter "name=^$name\$") ]] && sudo -n rm -f $work/kv/kv_ring_r0.bin $work/kv/kv_slots.bin; }
trap finish EXIT
drive() { sudo -n nvme smart-log /dev/nvme0 2> /dev/null | grep -E "^temperature|Thermal Management" | tr -s ' \t' ' ' | xargs -d '\n' echo "drive $1:"; }
until_free() { until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done; }

tests() {
    [[ $(cat "$out/tests-passed" 2> /dev/null) == "$WITH" ]] && return
    ready 40
    local files code; files=$(cd packages/spark_ds41 && ls tests/kernels/moe/test_*.py tests/kernels/test_deepseek_v41_tilelang_pdl.py tests/kernels/attention/test_deepseek_v41_tilelang.py \
        tests/kernels/attention/test_deepseek_v41_candidate_blocks.py tests/models/test_deepseek_v4_1_attention.py tests/models/test_deepseek_v4_1_sp_prefill.py) || stop "a test file is missing"
    $here/tests.sh "$out/tests" "$WITH" $BASE $files > "$out/tests.log" 2>&1; code=$?
    say "tests of $WITH: $(tail -1 "$out/tests.log"); $(grep -c 'fails in the base too' "$out/tests/tests.txt") files fail in the base too"
    [[ $code == 0 ]] || stop "$(grep -h 'FAILS ONLY' "$out/tests/tests.txt" | head -5 | tr '\n' ' ')"
    echo "$WITH" > "$out/tests-passed"
}

setup() {
    ready 60
    docker image inspect "$IMAGE" > /dev/null 2>&1 || stop "no image $IMAGE"
    local layer; for layer in 1 14; do ls $main/cache/spark-ds41f/engram-*/engram-layer$layer-tp1-rank0*.packed > /dev/null 2>&1 || stop "no packed Engram file of layer $layer for one Spark"; done
    local commit; for commit in $BASE $PROMPTS; do git cat-file -e "$commit^{commit}" || stop "no commit $commit"; done
    local ip; ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
    printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' \
        "$USER" "$(hostname)" "${ip:?this node is not in config/nodes.json}" > config/nodes-tp1.local.json
    rm -rf $work/prompts $work/vllm; mkdir -p $work/prompts $work/vllm
    git archive $PROMPTS docs | tar -x -C $work/prompts || stop "prompts"
    docker run --rm --network none --entrypoint tar "$IMAGE" -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C $work/vllm || stop "the image's tokenizers"
    local change; for change in $memory/vllm/*.patch; do patch -s -p1 -d $work/vllm < "$change" || stop "$change does not apply to the image"; done
    # As many slots as the freed memory gave on this node, the same number in every boot.
    local slots=5640 prompt_slots=526; [[ -s ~/one-spark-gains/out/slots ]] && read -r slots prompt_slots < ~/one-spark-gains/out/slots
    jq --argjson s "$slots" --argjson p "$prompt_slots" '.set.expert_offload = {global_slots: $s, prefill_memory_slots: $p}' $here/boot.json > $here/boot.local.json
    bin/spark --cluster-config $here/boot.local.json cluster start --replace --change-shape --unqualified-shape > "$out/plan.txt" 2>&1
    grep -q "^preflight: clean" "$out/plan.txt" || stop "the start would be refused: $(grep -E 'ERROR|refuse' "$out/plan.txt" | head -3 | tr '\n' ' ')"
    say "$(hostname), $(uname -r), $(git log -1 --format='%h %s'), $slots slots, $prompt_slots of them for prompts"
}

unpack() {  # unpack COMMIT: what the boot's container mounts. The recorder of routes is in every boot and writes only while kv/record-routes exists.
    rm -rf $work/arm; mkdir -p $work/arm
    git archive "$1:packages/spark_ds41" spark_ds41 | tar -x -C $work/arm || stop "unpacking $1"
    patch -s -p1 -d $work/arm < $here/routes.patch || stop "the recorder does not apply to $1"
    cp -r $work/vllm $work/arm/vllm
}

start() { bin/spark --cluster-config $here/boot.local.json cluster start --apply --replace --change-shape --unqualified-shape > "$1" 2>&1; }
ask() { ( cd $work/prompts && timeout "$1" python3 $repo/$here/client.py http://127.0.0.1:8000 "$2.json" "$3" ) > "$2.txt" 2>&1; }

boot() {  # boot NAME COMMIT [record]
    local dir=$out/$1 began code n=1
    grep -qx ok "$dir/client.txt" 2> /dev/null && return
    ready 40
    while [[ -e $out/$1.failed-$n ]]; do (( n++ )); done
    [[ -e $dir ]] && mv "$dir" "$out/$1.failed-$n"
    mkdir -p "$dir"; sudo -n rm -f $work/kv/kv_slots.bin $work/kv/record-routes
    unpack "$2"; until_free
    { date -u +%FT%TZ; echo "spark_ds41 of $2"; drive before; } > "$dir/summary.txt"
    began=$(date +%s)
    ( while sleep 0.5; do echo "$(date +%s) $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; done > "$dir/available.txt" ) & sampler=$!
    start "$dir/start.txt"; code=$?
    if [[ $code != 0 ]]; then  # the first start of new kernels compiles them beside the loaded model, and the memory guard may stop it
        docker logs --timestamps $name > "$dir/engine-first-start.log" 2>&1
        say "$1: the first start failed ($(grep -m1 ERROR "$dir/start.txt" | cut -c1-200)), trying once more"
        until_free; began=$(date +%s); start "$dir/start-2.txt"; code=$?
    fi
    local ready_at; ready_at=$(date +%s); echo "start exit $code after $(( ready_at - began )) s" >> "$dir/summary.txt"
    if [[ $code == 0 ]]; then
        docker exec -i $name python3 - /usr/local/lib/python3.14/dist-packages/spark_ds41 < $here/readers.py >> "$dir/summary.txt" 2>&1
        ask 1200 "$dir/client" again,turn,new,tail,one,four
        if [[ ${3:-} == record ]] && grep -qx ok "$dir/client.txt"; then
            sudo -n rm -f $work/kv/routes.bin; touch $work/kv/record-routes
            ask 400 "$dir/recorded" new,tail
            rm -f $work/kv/record-routes; sudo -n cp $work/kv/routes.bin "$dir/routes.bin"; sudo -n chown "$USER" "$dir/routes.bin"
        fi
    fi
    kill $sampler 2> /dev/null; sampler=
    awk -v r="$ready_at" '{ k = $1 < r ? "starting" : "serving"; if (!(k in m) || $2 < m[k]) m[k] = $2 }
        END { for (k in m) printf "lowest MemAvailable while %s: %.2f GiB\n", k, m[k] / 1048576 }' "$dir/available.txt" >> "$dir/summary.txt"
    drive after >> "$dir/summary.txt"
    docker logs --timestamps $name > "$dir/engine.log" 2>&1
    bin/spark --cluster-config $here/boot.local.json cluster stop --apply > "$dir/stop.txt" 2>&1
    say "$1: $(grep -hE '^start exit|lowest MemAvailable while|ABI' "$dir/summary.txt" | sed 's# /.*##' | tr '\n' ';') client $(tail -1 "$dir/client.txt" 2> /dev/null)"
    grep -qx ok "$dir/client.txt" 2> /dev/null || stop "boot $1 failed, see $1/"
    [[ $1 == without-1 ]] || python3 $here/compare.py answers "$out/without-1/client.json" "$dir/client.json" | tee -a "$out/node.log"
    [[ $1 == without-1 || ${PIPESTATUS[0]} == 0 ]] || stop "answers of $1 differ from the first boot's"
}

boots() {
    setup
    boot without-1 $BASE
    boot with-1 "$WITH"
    boot with-2 "$WITH"
    boot without-2 $BASE record
    python3 $here/compare.py times "$out" | tee "$out/compare.txt"
    docker rm $name > /dev/null
    sudo -n rm -rf $work/kv $work/arm $work/tests
    say "ALL DONE"
}

case ${1:-} in tests) tests ;; boots) boots ;; all) tests; boots ;; *) sed -n 2,9p "$0"; exit 2 ;; esac

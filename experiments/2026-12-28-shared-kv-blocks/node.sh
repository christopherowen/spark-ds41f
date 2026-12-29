#!/usr/bin/env bash
# Shared window blocks and ends on the drive against the build they go into, with 64 KiB pages, on one node.
#   node.sh tests                       the unit tests, no GPU, about two minutes
#   node.sh all SLOTS PROMPT_SLOTS      those if out/tests-passed does not name the package's commit, then boots: without, with, with, without; at most MINUTES (80)
# SLOTS and PROMPT_SLOTS are those of the build; the change gets 88 more SLOTS. How to start it: README.md.
# Needs the r12 image, the packed Engram files for one Spark and 58 GiB of free disk. Runs only while the holder in ~/spark-hold.json names
# "kv-memory-for-experts"; it writes neither the hold nor its heartbeat, uses a container name of its own (spark-ds41f-kv-blocks) and never touches
# another container. Stops at the first boot that fails and before a boot that finds less than 40 GiB of free disk. The same command goes on after a
# stop: a boot that ended well is not repeated. Results: ~/shared-kv-blocks/out. The engine's 16 GB for saved conversations go when the script ends.
set -uo pipefail
BASE=${BASE:-f952a8872d0} MORE=88 KV_BASE=2751463424 KV_SHARED=1148313600 MINUTES=${MINUTES:-80}
IMAGE=spark-ds41f:exp-candidate-91-r12 name=spark-ds41f-kv-blocks
main=~/projects/spark-ds41f work=~/shared-kv-blocks repo=~/shared-kv-blocks/repo out=~/shared-kv-blocks/out
here=experiments/2026-12-28-shared-kv-blocks patches=experiments/2026-12-28-memory-for-experts/vllm
mkdir -p "$out" $work/kv $work/arm; began_all=$(date +%s)
say() { echo "$(date -u +%T) $*" | tee -a "$out/node.log"; }
stop() { say "STOPPED: $*"; exit 1; }
free_disk() { df --output=avail -BG ~ | tail -1 | tr -dc 0-9; }
ready() {
    [[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"kv-memory-for-experts"* ]] || stop "the hold of this node does not name this work"
    local others; others=$(docker ps --format '{{.Names}}')
    [[ ${1:-} == tests ]] && others=$(grep -vE '^spark-ds41f-(save|window)-' <<< "$others")  # tests that may run beside these; a boot runs alone
    [[ -z $others ]] || stop "a container runs on this node: $(xargs <<< "$others")"
    local need=40; [[ -e $work/kv/kv_ring_r0.bin ]] || need=58
    (( $(free_disk) >= need )) || stop "$(free_disk) GiB of free disk, $need needed"
}
sampler=
finish() { [[ $sampler ]] && kill "$sampler" 2> /dev/null; [[ -z $(docker ps -q --filter "name=^$name\$") ]] && sudo -n rm -f $work/kv/kv_ring_r0.bin $work/kv/kv_slots.bin; }
trap finish EXIT
drive() { sudo -n nvme smart-log /dev/nvme0 2> /dev/null | grep -E "^temperature|Thermal Management" | tr -s ' \t' ' ' | xargs -d '\n' echo "drive $1:"; }
until_free() { until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done; }

setup() {
    ready "$1"
    docker image inspect "$IMAGE" > /dev/null 2>&1 || stop "no image $IMAGE"
    cd $repo || exit 1
    git cat-file -e "$BASE^{commit}" || stop "no commit $BASE"
    local ip; ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
    printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' \
        "$USER" "$(hostname)" "${ip:?this node is not in config/nodes.json}" > config/nodes-tp1.local.json
    if [[ ! -e $work/vllm/patched ]]; then
        rm -rf $work/vllm; mkdir -p $work/vllm
        docker run --rm --network none --entrypoint tar "$IMAGE" -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C $work/vllm || stop "the image's tokenizers"
        # a base without these patches runs the image's own two files
        local change; for change in "$patches"/*.patch; do [[ -e $change ]] || continue; patch -s -p1 -d $work/vllm < "$change" || stop "$change does not apply to the image"; done
        touch $work/vllm/patched
    fi
    say "$(hostname), $(uname -r), $(git log -1 --format='%h %s')"
}

unpack() {  # unpack COMMIT: the spark_ds41 of the next boot
    rm -rf $work/arm; mkdir -p $work/arm
    git archive "$1:packages/spark_ds41" spark_ds41 | tar -x -C $work/arm || stop "unpacking $1"
}

tests() {
    local C=tests/v1/core model mounts=() m new old
    sudo -n rm -rf "$out/tests"; mkdir -p "$out/tests"
    read -r -a model < <(python3 -c 'import sys; sys.path.insert(0, "scripts"); import release_tests as r; mounts, path = r.served_model(); print(path, *[f"{a}:{b}:ro" for a, b in mounts])')
    (( ${#model[@]} > 1 )) || stop "the model's place"
    for m in "${model[@]:1}"; do mounts+=(-v "${m/#\~/$HOME}"); done
    one() {  # one NAME FILE...
        local n=$1 code; shift; mkdir -p "$out/tests/$n"
        docker run --rm --name "$name-test-$n" --gpus all --network none --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory 24g \
            -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e DS41F_SNAPSHOT="${model[0]}" \
            -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram -e DIRECT_IO_TEST_DIR=/c/direct -e READER_TEST_DIR=/c \
            -v "$repo/scripts/release_tests:/b:ro" -v "$out/tests/$n:/c" "${mounts[@]}" \
            -v "$repo/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$repo/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" \
            -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint timeout "$IMAGE" 600 python3 -m pytest -q -rfE --durations=3 -o faulthandler_timeout=20 -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models \
            --basetemp=/c/tmp "$@" > "$out/tests/$n.txt" 2>&1
        code=$?; echo "$code $n: $(tail -1 "$out/tests/$n.txt")" >> "$out/tests/all.txt"; sudo -n rm -rf "$out/tests/$n"
    }
    new=($C/test_shared_window.py $C/test_ends_on_drive.py $C/test_saved_ends.py $C/test_ced_prefix_restore.py $C/test_ced_prefix_window.py $C/test_waiting_prefix_hits.py)
    old=($C/test_kv_cache_ds41_seams.py $C/test_prefix_group_validity.py $C/test_prefix_cache_retention_probe.py $C/test_kv_offload_prefill_segments.py)
    one shared "${new[0]}" & one drive "${new[1]}" & one ends "${new[@]:2}" &
    one offload "${old[@]}" tests/v1/worker/test_kv_block_zeroer.py tests/v1/worker/test_nvme_inflight_d2h.py &
    one scheduler $C "${new[@]/#/--ignore=}" "${old[@]/#/--ignore=}" tests/v1/worker/test_prompt_rows.py &
    docker run --rm --name "$name-test-repo" --network none --memory 8g --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -v "$repo:/r:ro" -w /r --entrypoint python3 "$IMAGE" \
        -m pytest -q -p no:cacheprovider tests/test_kv_capacity.py tests/test_undefined_globals.py > "$out/tests/repo.txt" 2>&1; echo "$? repo: $(tail -1 "$out/tests/repo.txt")" >> "$out/tests/all.txt"
    wait
    say "tests at $(git log -1 --format=%h): $(sed 's/^[0-9]* //' "$out/tests/all.txt" | tr '\n' ';')"
    ! grep -qv '^0 ' "$out/tests/all.txt"
}

profile() {  # profile SLOTS PROMPT_SLOTS KV_BYTES
    jq --argjson s "$1" --argjson p "$2" --argjson k "$3" '.set.expert_offload = {global_slots: $s, prefill_memory_slots: $p} | .set.sizing = {kv_cache_memory_bytes: $k}' \
        $here/boot.json > $here/boot.local.json
}

start() { bin/spark --cluster-config $here/boot.local.json cluster start --apply --replace --change-shape --unqualified-shape > "$1" 2>&1; }

boot() {  # boot NAME COMMIT SLOTS PROMPT_SLOTS KV_BYTES GROUPS
    local dir=$out/$1 began code n=1 left=$(( began_all + MINUTES * 60 - $(date +%s) ))
    grep -qx ok "$dir/client.txt" 2> /dev/null && return
    ready
    (( left > 480 )) || stop "$(( left / 60 )) minutes left, too few for $1"
    while [[ -e $out/$1.failed-$n ]]; do (( n++ )); done
    [[ -e $dir ]] && mv "$dir" "$out/$1.failed-$n"
    mkdir -p "$dir"
    sudo -n rm -f $work/kv/kv_slots.bin  # each boot starts without saved conversations
    unpack "$2"; profile "$3" "$4" "$5"; until_free
    { date -u +%FT%TZ; echo "spark_ds41 of $(git log -1 --format='%h' "$2"), $3 slots, $4 of them for prompts, $5 bytes of KV cache"; drive before; } > "$dir/summary.txt"
    began=$(date +%s)
    ( while sleep 0.5; do echo "$(date +%s) $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; done > "$dir/available.txt" ) & sampler=$!
    start "$dir/start.txt"; code=$?
    if [[ $code != 0 ]]; then  # the first start of new kernels compiles them beside the loaded model, and the memory guard may stop it
        docker logs --timestamps $name > "$dir/engine-first-start.log" 2>&1
        say "$1: the first start failed ($(grep -m1 ERROR "$dir/start.txt" | cut -c1-200)), trying once more"
        until_free; began=$(date +%s); start "$dir/start-2.txt"; code=$?
    fi
    local ready_at; ready_at=$(date +%s)
    echo "start exit $code after $(( ready_at - began )) s" >> "$dir/summary.txt"
    if [[ $code == 0 ]]; then
        timeout 1700 python3 $here/client.py http://127.0.0.1:8000 "$dir/client.json" "$6" $(( began_all + MINUTES * 60 - 330 )) > "$dir/client.txt" 2>&1
    fi
    kill $sampler 2> /dev/null; sampler=
    awk -v b="$began" -v r="$ready_at" '$1 >= b { k = $1 < r ? "starting" : "serving"; if (!(k in m) || $2 < m[k]) m[k] = $2 }
        END { for (k in m) printf "lowest MemAvailable while %s: %.2f GiB\n", k, m[k] / 1048576 }' "$dir/available.txt" >> "$dir/summary.txt"
    drive after >> "$dir/summary.txt"
    docker logs --timestamps $name > "$dir/engine.log" 2>&1
    grep -E "KV cache size|kv_cache_memory|startup complete|global_slots|reempt|without memory|ERROR|Traceback" "$dir/engine.log" | cut -c1-400 | tail -20 >> "$dir/summary.txt"
    bin/spark --cluster-config $here/boot.local.json cluster stop --apply > "$dir/stop.txt" 2>&1
    say "$1: $(grep -hE '^start exit|lowest MemAvailable while' "$dir/summary.txt" | tr '\n' ';') client $(tail -2 "$dir/client.txt" 2> /dev/null | tr '\n' ' ')"
    grep -qx ok "$dir/client.txt" 2> /dev/null || stop "boot $1 failed, see $1/"
}

[[ ${1:-} == tests || ${1:-} == all ]] || { sed -n 2,11p "$0"; exit 2; }
setup "$1"
change=$(git log -1 --format=%h --abbrev=11 -- packages/spark_ds41/spark_ds41)
[[ $1 == tests ]] || { slots=${2:?SLOTS of the build} prompts=${3:?PROMPT_SLOTS of the build}; }
if ! grep -qs "^$change\$" "$out/tests-passed"; then tests && echo "$change" > "$out/tests-passed" || stop "tests failed, see out/tests"; fi
[[ $1 == all ]] || { say "TESTS DONE"; exit; }
talks=c1,c4,chats,short,long,huge,back
boot base-1 $BASE "$slots" "$prompts" $KV_BASE $talks,full,back,once,again,nocache
boot shared-1 "$change" $(( slots + MORE )) "$prompts" $KV_SHARED $talks,full,back,once,again,nocache
boot shared-2 "$change" $(( slots + MORE )) "$prompts" $KV_SHARED $talks,back,once,again,nocache
boot base-2 $BASE "$slots" "$prompts" $KV_BASE $talks,back,once,again,nocache
python3 $here/compare.py "$out" > "$out/compare.txt"; cat "$out/compare.txt"
docker rm $name > /dev/null
say "ALL DONE"

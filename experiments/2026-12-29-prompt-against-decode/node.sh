#!/usr/bin/env bash
# The repair of the window of continued turns, on one node without another engine.
#   node.sh tests                       the unit tests, with the GPU: the new tests on BASE's code, where they must fail, then all of them on this commit. About 3 minutes
#   node.sh files NAME FILES...         any test files of packages/spark_ds41 with this commit's code
#   node.sh boots SLOTS PROMPT_SLOTS    one Spark's engine with BASE's code, then with this commit's; turns.py asks both, nearer.py compares. About 35 minutes
# Needs the r12 image, and for the boots the packed Engram files for one Spark and 58 GiB of free disk. Runs only while the holder in ~/spark-hold.json names
# "prompt-against-decode"; with sonar-turns.patch applied to a copy of Sonar in ~/prompt-against-decode/sonar it runs that too. It writes neither the hold nor its heartbeat and touches no container but its own (spark-ds41f-turns). Results: ~/prompt-against-decode/out.
set -uo pipefail
BASE=${BASE:-1a83e62e2bf} KV=2751463424 IMAGE=spark-ds41f:exp-candidate-91-r12 name=spark-ds41f-turns
main=~/projects/spark-ds41f work=~/prompt-against-decode repo=~/prompt-against-decode/repo out=~/prompt-against-decode/out
here=experiments/2026-12-29-prompt-against-decode
mkdir -p "$out" $work/kv; cd $repo || exit 1
say() { echo "$(date -u +%T) $*" | tee -a "$out/node.log"; }
stop() { say "STOPPED: $*"; exit 1; }
[[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"prompt-against-decode"* ]] || stop "the hold of this node does not name this work"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node: $(docker ps --format '{{.Names}}' | xargs)"
docker image inspect "$IMAGE" > /dev/null 2>&1 || stop "no image $IMAGE"
git cat-file -e "$BASE^{commit}" || stop "no commit $BASE"
say "$(hostname), $(uname -r), $(git log -1 --format='%h %s')"

unpack() {  # unpack COMMIT DIRECTORY: this commit's tests with the spark_ds41 of COMMIT
    rm -rf "$2"; mkdir -p "$2"
    git archive HEAD:packages/spark_ds41 | tar -x -C "$2" && rm -r "$2/spark_ds41" && git archive "$1:packages/spark_ds41" spark_ds41 | tar -x -C "$2" || stop "unpacking $1"
}

tests() {  # tests NAME COMMIT PYTEST_ARGUMENTS...
    local n=$1 model mounts=() m c=$work/tests-$1; unpack "$2" $c/arm; shift 2; mkdir -p "$out/tests" $c/c
    read -r -a model < <(python3 -c 'import sys; sys.path.insert(0, "scripts"); import release_tests as r; mounts, path = r.served_model(); print(path, *[f"{a}:{b}:ro" for a, b in mounts])')
    (( ${#model[@]} > 1 )) || stop "the model's place"
    for m in "${model[@]:1}"; do mounts+=(-v "${m/#\~/$HOME}"); done
    docker run --rm --name "$name-tests-$n" --gpus all --network none --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory 24g \
        -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e DS41F_SNAPSHOT="${model[0]}" -e TILELANG_CACHE_DIR=/c/tilelang \
        -v "$repo/scripts/release_tests:/b:ro" -v "$c/c:/c" "${mounts[@]}" \
        -v "$c/arm/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$c/arm:/opt/spark-ds41f/candidate/spark_ds41:ro" \
        -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint timeout "$IMAGE" 1200 python3 -m pytest -q -rfE --durations=5 -p no:cacheprovider -p tblib_stub -p offline_skip -p deepseek_models \
        --basetemp=/c/tmp "$@" > "$out/tests/$n.txt" 2>&1
    say "$n: exit $?, $(tail -1 "$out/tests/$n.txt")"; sudo -n rm -rf $c
}

boot() {  # boot NAME COMMIT
    local dir=$out/$1 n; mkdir -p "$dir"; unpack "$2" $work/arm; sudo -n rm -f $work/kv/kv_slots.bin
    for n in 1 2; do  # the first start of new kernels compiles them beside the loaded model, and the memory guard may stop it
        until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
        bin/spark --cluster-config $here/boot.local.json cluster start --apply --replace --change-shape --unqualified-shape > "$dir/start-$n.txt" 2>&1 && break
        docker logs --timestamps $name > "$dir/engine-start-$n.log" 2>&1
        say "$1: start $n failed ($(grep -m1 ERROR "$dir/start-$n.txt" | cut -c1-200))"
        [[ $n == 1 ]] || stop "$1 did not start, see $1/"
    done
    timeout 1200 python3 $here/turns.py http://127.0.0.1:8000 "$dir/turns.json" > "$dir/turns.txt" 2>&1
    say "$1, spark_ds41 of $(git log -1 --format=%h "$2"): exit $?, $(tail -1 "$dir/turns.txt")"
    [[ -d $work/sonar ]] && (cd $work/sonar && timeout 400 python3 -c 'import json; from sonar import determinism as d
rows = d.next_turns(d.Client("http://127.0.0.1:8000", extra_body={"chat_template_kwargs": {"enable_thinking": False}}), d.PROMPTS[:1])
print(json.dumps(rows, indent=1)); print("sonar-turns.patch,", len(rows), "next turns:", d._diffs(rows))' > "$dir/sonar.txt" 2>&1; say "$1, $(tail -1 "$dir/sonar.txt")")
    docker logs --timestamps $name > "$dir/engine.log" 2>&1
    bin/spark --cluster-config $here/boot.local.json cluster stop --apply > "$dir/stop.txt" 2>&1
}

case ${1:-} in
tests)
    [[ -d $work/sonar ]] && (cd $work/sonar && python3 -m unittest tests.test_probes > "$out/sonar-test.txt" 2>&1; say "sonar-turns.patch: $(tail -1 "$out/sonar-test.txt")")
    core=tests/v1/core replay=tests/kernels/attention/test_deepseek_v41_ced_replay.py
    tests before "$BASE" $replay -k "next_turn or chunkings" &
    tests after HEAD $replay -k "next_turn or chunkings" &
    tests replay HEAD $replay -k "not next_turn and not chunkings" &
    tests core HEAD $core/test_ced_prefix_window.py $core/test_ced_prefix_restore.py $core/test_saved_ends.py $core/test_decoder_rows_reach_every_node.py \
        $core/test_mid_size_prompts_pass.py tests/v1/worker/test_prompt_rows.py &
    tests model HEAD tests/v1/attention/test_deepseek_v41_ced_metadata.py tests/models/test_deepseek_v4_1_ced_model.py tests/models/test_deepseek_v4_1_glp.py \
        tests/models/test_deepseek_v4_1_lora.py tests/models/test_engram_vision_timeout.py &
    wait ;;
files)
    tests "${2:?NAME}" HEAD "${@:3}" ;;
boots)
    ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
    printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' \
        "$USER" "$(hostname)" "${ip:?this node is not in config/nodes.json}" > config/nodes-tp1.local.json
    jq --argjson s "${2:?SLOTS of the build}" --argjson p "${3:?PROMPT_SLOTS of the build}" --argjson k $KV \
        '.set.expert_offload = {global_slots: $s, prefill_memory_slots: $p} | .set.sizing = {kv_cache_memory_bytes: $k}' $here/boot.json > $here/boot.local.json
    boot before "$BASE"
    boot after HEAD
    python3 $here/nearer.py "$out/before/turns.json" "$out/after/turns.json" > "$out/nearer.txt" 2>&1
    docker rm $name > /dev/null; sudo -n rm -rf $work/kv ;;
*) sed -n 2,7p "$0"; exit 2 ;;
esac
say "DONE"

#!/usr/bin/env bash
# boots.sh   Six boots of one Spark, about 100 minutes: rounds four to six, and two changes on top, each alone. Both share the base's boots. In the order base names rows rows names base.
#   base     8705c124767, exp/2026-12-29-rounds-four-to-six
#   names    this branch: which missing experts of copied text are read ahead
#   rows     78aa1eeda33, exp/2026-12-29-prompt-victims-last-step: a prompt keeps for its answer what the next 8 rows use, not the next 60
# NAMES=... is needed, the commit of this branch. BASE=... ROWS=... take a later tip. BOOTS="..." takes others. LAST=0955: no boot starts after 09:55 UTC.
# Only while the hold names prompt-victims, no container runs and nobody asks for the node on dgx1. Stops when an answer differs. Refreshes the heartbeat, leaves the hold as it is.
# After base-2's requests, if ~/prompt-victims/blocks/ has free_blocks_logger.py and slow_steps.py of exp/2026-12-29-contiguous-memory: four minutes more, for single steps while that logger runs.
# Results in ~/prompt-victims/names. In a clean checkout of this branch at ~/projects/prompt-victims, from a copy of this file outside it:
#   NAMES=... setsid -f bash ~/prompt-victims/names.sh > ~/prompt-victims/names.txt 2>&1 < /dev/null
set -uo pipefail
declare -A version=([base]=${BASE:-8705c124767} [names]=${NAMES:?the commit of this branch} [rows]=${ROWS:-78aa1eeda33})
main=~/projects/spark-ds41f repo=~/projects/prompt-victims out=~/prompt-victims/names image=spark-ds41f:exp-candidate-91-r12
here=experiments/2026-12-29-copied-text-by-time tools=experiments/2026-12-28-pair-counts-by-row name=spark-ds41f-prompt-victims url=http://127.0.0.1:8000
say() { echo "$(date -u +%T) $*"; }
stop() { say "STOP: $*"; exit 1; }
mine() { [[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *prompt-victims* ]]; }
asked() {  # whether a request on this node, or a request or somebody else's hold on dgx1 that names this node, all or none, says to wait
    local file text; text=$(cat ~/spark-request.json 2> /dev/null)
    [[ -z $text || ( $text == *rework-921-923-32* && $text == *2026-11-06T20:29:12Z* ) ]] || return 0  # that one was left behind
    for file in spark-request spark-hold; do
        text=$(timeout 15 ssh -o BatchMode=yes dgx1 "cat ~/$file.json 2> /dev/null; true") || stop "dgx1 does not answer"
        [[ -n $text && $text != *prompt-victims* && ( $text == *$(hostname)* || $text == *'"all'* || $text != *dgx[1-4]* ) ]] && return 0
    done
    return 1
}
start_id() { echo "node started $(uptime -s), $(cat /proc/sys/kernel/random/boot_id)"; }  # boots before and after a restart are not compared
available() { awk '/MemAvailable/{print int($2 / 1048576)}' /proc/meminfo; }
drive() { sudo -n nvme smart-log /dev/nvme0 2> /dev/null | grep -iE "^temperature|Thermal Management" | tr -s ' \t' ' ' | tr '\n' ';'; echo; }  # it slows down when hot
mine || stop "the hold does not name prompt-victims"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
[[ $(getconf PAGESIZE) == 65536 ]] || stop "this node has other pages than the profile"
docker image inspect $image > /dev/null 2>&1 || stop "the r12 image is not on this node"
engram=$(ls $main/cache/spark-ds41f/engram-*/engram-layer14-tp1-rank0-*.packed 2> /dev/null | head -1)
[[ -n $engram ]] || stop "one Spark's Engram files are missing"
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) > 40 )) || stop "less than 40 GiB of the disk are free"
cd $repo && [[ -z $(git status --porcelain) ]] || stop "the checkout"
$tools/setup.sh "${version[@]}" || stop "the node map"
mkdir -p "$out"
heartbeat() {
    while mine; do
        python3 - <<'H'
import fcntl, json, os, time
from pathlib import Path
hold = Path.home() / "spark-hold.json"
with open(Path.home() / "spark-hold.lock", "a") as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    found = json.loads(hold.read_text())
    if "prompt-victims" in found["holder"]:
        found["heartbeat"] = time.strftime("%FT%TZ", time.gmtime())
        new = hold.with_name(f"spark-hold.json.{os.getpid()}"); new.write_text(json.dumps(found, indent=2) + "\n"); os.replace(new, hold)
H
        sleep 120
    done
}
heartbeat > /dev/null 2>&1 & heart=$!; trap 'kill $heart 2> /dev/null' EXIT
spark() { bin/spark --cluster-config $here/boot.json "$@"; }

blocks() {  # blocks FOLDER   do steps take longer while the kernel compacts memory? The logger gives up root at once and ends by itself after 12 minutes.
    mkdir -p "$1"; sudo -n python3 ~/prompt-victims/blocks/free_blocks_logger.py "$1" "$(id -un)" 0.2 0.25 > "$1/logger.txt" 2>&1 < /dev/null &
    sleep 3; python3 $here/client.py $url "$1/client.json" steps > "$1/client.txt" 2>&1
    kill "$(cat "$1/pid")"; python3 ~/prompt-victims/blocks/slow_steps.py "$1/free-blocks.jsonl" "$1/times.json" 2>&1 | tee "$1/slow-steps.txt"
}

boot() {  # boot NAME COMMIT
    local to=$out/$1 arm=$repo/cache/prompt-victims/arm start code
    mkdir -p "$to" $repo/cache/prompt-victims-kv && rm -rf $repo/cache/prompt-victims/arm && mkdir -p $arm/vllm
    sudo -n rm -f $repo/cache/prompt-victims-kv/kv_slots.bin  # every boot begins without saved conversations
    git archive "$2:packages/spark_ds41" spark_ds41 | tar -x -C $arm || return 1
    docker run --rm --network none --entrypoint tar $image -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C $arm/vllm \
        && patch -s -p1 -d $arm/vllm < "$(ls experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/0061-*.patch)" || return 1
    { date -u +%FT%TZ; hostname; uname -r; start_id; echo "scripts $(git rev-parse HEAD), engine $(git rev-parse "$2")"; drive; python3 $tools/drive.py "$engram"; } | tee "$to/summary.txt"
    for start in 1 2; do  # the first start of new kernels compiles them beside the loaded model, and the memory guard may stop it
        for i in {1..300}; do (( $(available) > 110 )) && break; sleep 2; done
        (( $(available) > 110 )) || { say "less than 110 GiB available"; return 1; }
        spark cluster start --apply --replace --change-shape --unqualified-shape > "$to/start-$start.txt" 2>&1; code=$?
        [[ $code == 0 ]] && break
        docker logs --timestamps $name > "$to/engine-start-$start.log" 2>&1; say "$1: start $start failed: $(grep -m1 "ERROR\|FAIL\|refuse" "$to/start-$start.txt" | cut -c1-300)"
    done
    if [[ $code == 0 ]]; then
        docker inspect $name --format '{{index .Config.Labels "spark.code"}}' | tee "$to/code.txt"
        [[ $(docker exec $name sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/expert_slots/cache.py | cut -c1-16) == $(git show "$2:packages/spark_ds41/spark_ds41/expert_slots/cache.py" | sha256sum | cut -c1-16) ]] || { say "the engine does not run $2"; code=1; }
        [[ $code != 0 ]] || python3 $here/client.py $url "$to/client.json" 2>&1 | tee "$to/client.txt"
        [[ $code != 0 || $1 != base-2 || ! -f ~/prompt-victims/blocks/slow_steps.py ]] || blocks "$to/blocks"
    fi
    docker logs --timestamps $name > "$to/engine.log" 2>&1
    spark cluster stop --apply > "$to/stop.txt" 2>&1; docker rm $name >> "$to/stop.txt" 2>&1; drive >> "$to/summary.txt"
    say "$1: $(grep -c 'io_uring_submit failed' "$to/engine.log") failed submits, $(grep -cE ' ERROR |Traceback' "$to/engine.log") errors, client $(tail -1 "$to/client.txt" 2> /dev/null)"
    [[ $code == 0 && $(tail -1 "$to/client.txt" 2> /dev/null) == ok ]]
}

say "at $(git log --oneline -1)"; done=()
for one in ${BOOTS:-base-1 names-1 rows-1 rows-2 names-2 base-2}; do
    if [[ $(tail -1 "$out/$one/client.txt" 2> /dev/null) != ok ]]; then
        mine || stop "the hold names somebody else, before $one"
        asked && stop "a request or a hold, before $one"
        [[ -z $(docker ps -q) ]] || stop "a container runs on this node, before $one"
        [[ -z ${LAST:-} ]] || (( 10#$(date -u +%H%M) < 10#$LAST )) || stop "after $LAST UTC, before $one"
        say "$one ${version[${one%-*}]}"; boot "$one" "${version[${one%-*}]}" < /dev/null || stop "$one"
    fi
    grep -qF "$(start_id | cut -d, -f2)" "$out/$one/summary.txt" || stop "$one ran before this node's last restart: move it aside and begin again"
    done+=("$one"); (( ${#done[@]} > 1 )) || continue
    python3 $here/compare.py --answers "$out" "${done[@]}" || stop "$one answers otherwise than ${done[0]}"
    python3 $here/compare.py "$out" "${done[@]}" > "$out/compare.txt"
done
cat "$out/compare.txt"; say "ALL DONE"

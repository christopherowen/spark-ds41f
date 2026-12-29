#!/usr/bin/env bash
# boots.sh OUTDIR HOLDER END [ARM-NUMBER ...]   Boots of one Spark, one after the other, about ten minutes each: `base` is round five, `counts` has the pair counts
# behind the launch, `head` the head in two passes. Without a list: base-1 counts-1 head-1 head-2 counts-2 base-2. END is UTC (2026-12-29T11:00:00Z); no boot
# starts with less than eleven minutes left. HOLDER is the exact `holder` of ~/spark-hold.json, looked at before every boot. No container may run; it stops only
# its own engine. The first boot that fails ends the series. With PLAN=1 it only prints what the first start would do.
# The client, the guard and the evaluation come from the boots that measured the draft price (exp/2026-12-29-eviction-boots, fetched as $tools).
set -uo pipefail
out=$(realpath -m "$1") holder=$2 end=$(date -d "$3" +%s) tools=41d35e737bc own=spark-ds41f-counts-head work=~/counts-head-work main=~/projects/spark-ds41f; shift 3
declare -A arms=([base]=8a2a5628e024ab2ea51b08716ac65f17ef692b41 [counts]=8fe62c7d3ce64538f9b4ea114881346235b3344f [head]=c5f3cc340afaa8caa458e7beffb06a77e30fb5bb)
(( $# )) || set -- base-1 counts-1 head-1 head-2 counts-2 base-2
here=experiments/2026-12-29-counts-and-head-boots; cd "$(git rev-parse --show-toplevel)" || exit 1
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
free() {
    [[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])') == "$holder" ]] || stop "the hold does not name $holder"
    [[ -z $(docker ps -q) && -z $(docker ps -aq --filter "name=^$own\$") ]] || stop "a container runs or is left"
}
free; [[ -z $(git status --porcelain) ]] || stop "the checkout is not clean"
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) > 40 )) || stop "less than 40 GiB of the disk are free"
P=$work/tools/experiments/2026-12-28-draft-price-boots G=$work/tools/experiments/2026-12-28-pair-counts-by-row
prepare() {  # the arm's package and an empty place for saved conversations
    sudo -n rm -rf $work; mkdir -p $work/arm/vllm $work/kv $work/tools
    git archive "$1:packages/spark_ds41" | tar -x -C $work/arm && git archive $tools experiments/2026-12-28-draft-price-boots experiments/2026-12-28-pair-counts-by-row | tar -x -C $work/tools \
        && docker run --rm --network none --entrypoint tar spark-ds41f:exp-candidate-91-r12 -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C $work/arm/vllm \
        && patch -s -p1 -d $work/arm/vllm < experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/0061-*.patch
}
ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' "$USER" "$(hostname)" "${ip:?}" > config/nodes-tp1.local.json
spark() { bin/spark --cluster-config $here/boot.json cluster "$@"; }
if [[ -n ${PLAN:-} ]]; then prepare "${arms[${1%-*}]}" && spark start --change-shape --unqualified-shape; sudo -n rm -rf $work; exit; fi
for name; do [[ -n ${arms[${name%-*}]:-} && ! -e $out/$name ]] || stop "$name is unknown or there from before"; done
boots=()
for name; do
    (( end - $(date +%s) >= 660 )) || { echo "$(date -u +%T) no time left for $name"; break; }
    free; mkdir -p "$out/$name"; to=$out/$name; prepare "${arms[${name%-*}]}" || stop "the package or the tools of $name"
    for i in {1..300}; do (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )) && break; sleep 2; done
    python3 $P/cpu_lists.py > "$to/summary.txt" || stop "free memory still waits on the CPUs' own lists"
    { date -u +%FT%TZ; echo "arm ${arms[${name%-*}]}, scripts $(git rev-parse HEAD)"; hostname; uname -r; sudo -n nvme smart-log /dev/nvme0n1 | grep -E "^temperature|T1 Trans"; } >> "$to/summary.txt"
    sudo -n python3 $G/guard.py --container $own 2.5 40 > "$to/guard.txt" 2>&1 & guard=$!
    spark start --apply --change-shape --unqualified-shape > "$to/start.txt" 2>&1; code=$?
    grep -m1 '^ *code:' "$to/start.txt" | tee -a "$to/summary.txt"; echo "$name start exit $code $(date -u +%T)" | tee -a "$to/summary.txt"
    [[ $code != 0 ]] || timeout 900 python3 $P/client.py http://127.0.0.1:8000 "$to/client.json" straight,four > "$to/client.txt" 2>&1
    docker logs --timestamps $own > "$to/engine.log" 2>&1
    spark stop --apply > "$to/stop.txt" 2>&1; docker rm $own >> "$to/stop.txt" 2>&1
    sleep 1; left=$(pgrep -P $guard) && sudo -n kill $left
    { cat "$to/guard.txt"; sudo -n nvme smart-log /dev/nvme0n1 | grep -E "^temperature|T1 Trans"; } >> "$to/summary.txt"
    echo "$name errors in the log: $(grep -cE ' ERROR |Traceback' "$to/engine.log") $(date -u +%T)" | tee -a "$to/summary.txt"
    grep -h "expert_pool_timing\] " "$to/engine.log" | sed "s/.*expert_pool_timing\] //" > "$to/pool-times.txt"
    [[ $code == 0 && $(tail -1 "$to/client.txt") == ok ]] || stop "$name did not finish, see $to"
    boots+=("$name"); python3 $G/compare.py "$out" $(printf '%s\n' "${boots[@]}" | sort -s -t- -k1,1) > "$out/compare.txt" 2>&1
done
sudo -n rm -rf $work; cat "$out/compare.txt"; echo "BOOTS DONE $(date -u +%T)"

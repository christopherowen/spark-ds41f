#!/usr/bin/env bash
# confirm.sh OUTDIR HOLDER   One boot of one Spark with this checkout's code, 0.2 as the price of a drafted row: answers and speed with one and four requests,
# and each step's drafts. About thirteen minutes. HOLDER is the exact `holder` of ~/spark-hold.json. No container may run; it stops only its own engine.
# The comparison is the recorded boot of the same code without the change, on dgx1 ($base). COPIES=FILE adds the client's `copies` groups from an engine of that
# code on this node (`client.py URL FILE copies`), which $base does not have.
# The client, the guard and the evaluation come from the boots that measured the price (exp/2026-12-29-eviction-boots, fetched as $tools).
set -uo pipefail
out=$(realpath -m "$1") holder=$2 tools=41d35e737bc own=spark-ds41f-draft-price work=~/draft-price-confirm main=~/projects/spark-ds41f
here=experiments/2026-12-29-draft-price-for-candidate-91 base=experiments/2026-12-29-window-blocks-and-freed-memory/results/boot-1/client.json; cd "$(git rev-parse --show-toplevel)" || exit 1
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
[[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])') == "$holder" ]] || stop "the hold does not name $holder"
[[ -z $(docker ps -q) && -z $(docker ps -aq --filter "name=^$own\$") ]] || stop "a container runs or is left"
[[ ! -e $out ]] || stop "$out is there from before"
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) > 40 )) || stop "less than 40 GiB of the disk are free"
mkdir -p "$out/with-1" "$out/without-1"; python3 -c '
import json, os, sys
whole = json.load(open(sys.argv[1]))
if os.environ.get("COPIES"):
    whole["groups"] += [g for g in json.load(open(os.environ["COPIES"]))["groups"] if g["name"].startswith("copy")]
json.dump(whole, open(sys.argv[2], "w"))' $base "$out/without-1/client.json" || stop "the recorded boot"; sudo -n rm -rf $work; mkdir -p $work/arm $work/kv $work/tools
git archive HEAD:packages/spark_ds41 | tar -x -C $work/arm && git archive $tools experiments/2026-12-28-draft-price-boots experiments/2026-12-28-pair-counts-by-row | tar -x -C $work/tools || stop "the package or the tools"
mkdir $work/arm/vllm && docker run --rm --network none --entrypoint tar spark-ds41f:exp-candidate-91-r12 -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C $work/arm/vllm \
    && patch -s -p1 -d $work/arm/vllm < experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/0061-*.patch || stop "the tokenizer files of vLLM patch 0061"
[[ -z ${PLAN:-} ]] || { bin/spark --cluster-config $here/boot.json cluster start --change-shape --unqualified-shape; sudo -n rm -rf $work "$out"; exit; }  # only what the start would do
P=$work/tools/experiments/2026-12-28-draft-price-boots G=$work/tools/experiments/2026-12-28-pair-counts-by-row
ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' "$USER" "$(hostname)" "${ip:?}" > config/nodes-tp1.local.json
for i in {1..300}; do (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )) && break; sleep 2; done
python3 $P/cpu_lists.py > "$out/with-1/summary.txt" || stop "free memory still waits on the CPUs' own lists"
{ git log -1 --format='%H %s'; hostname; uname -r; } >> "$out/with-1/summary.txt"
sudo -n python3 $G/guard.py --container $own 2.5 40 > "$out/with-1/guard.txt" 2>&1 & guard=$!
bin/spark --cluster-config $here/boot.json cluster start --apply --change-shape --unqualified-shape > "$out/with-1/start.txt" 2>&1; code=$?
grep -m1 '^ *code:' "$out/with-1/start.txt" | tee -a "$out/with-1/summary.txt"; echo "start exit $code" | tee -a "$out/with-1/summary.txt"
if [[ $code == 0 ]]; then
    docker inspect $own --format '{{json .Args}} {{json .Config.Cmd}}' | grep -oE 'adaptive_verification_row_cost[^,}]{1,12}' | sort -u | tee -a "$out/with-1/summary.txt"
    timeout 900 python3 $P/client.py http://127.0.0.1:8000 "$out/with-1/client.json" straight,four,copies 2>&1 | tee "$out/with-1/client.txt"
fi
docker logs --timestamps $own > "$out/with-1/engine.log" 2>&1
bin/spark --cluster-config $here/boot.json cluster stop --apply > "$out/with-1/stop.txt" 2>&1; docker rm $own >> "$out/with-1/stop.txt" 2>&1
sleep 1; left=$(pgrep -P $guard) && sudo -n kill $left
cat "$out/with-1/guard.txt" >> "$out/with-1/summary.txt"; echo "errors in the log: $(grep -cE ' ERROR |Traceback' "$out/with-1/engine.log")" | tee -a "$out/with-1/summary.txt"
sudo -n rm -rf $work/kv $work/arm
[[ $code == 0 && $(tail -1 "$out/with-1/client.txt") == ok ]] || stop "the boot did not finish"
git show origin/exp/2026-12-29-eviction-boots:experiments/2026-12-28-draft-price-boots/steps.py > $work/steps.py && python3 $work/steps.py "$out" without-1 with-1 | tee "$out/steps.txt"
python3 $G/compare.py "$out" without-1 with-1 | tee "$out/compare.txt"; echo "DONE $(date -u +%T)"

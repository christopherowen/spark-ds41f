#!/usr/bin/env bash
# One boot on this node: arm.sh NAME-NUMBER COMMIT OUTDIR   (NAME: with, without or held, the profile of that name in this folder)
# CLIENT is another client to run; a name without a profile takes that of held. CHECK holds spark_ds41f of exp/2026-12-29-start-checks-package.
# Starts the engine with that commit's spark_ds41, runs client.py, keeps the log and stops the engine.
set -uo pipefail
: "${CHECK:?}"; name=$1 commit=$2; out=$(realpath -m "$3")/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-draft-price-boots tools=experiments/2026-12-28-pair-counts-by-row own=spark-ds41f-draft-price
client=${CLIENT:-$here/client.py} profile=$here/${name%-*}.json; [[ -e $profile ]] || profile=$here/held.json; [[ -e $profile ]] || { echo "no profile $profile"; exit 1; }
stop() { echo "$name: $*: nothing started"; exit 1; }
wait_free() { for i in {1..300}; do (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )) && return; sleep 2; done; return 1; }
engine_start() { bin/spark --cluster-config "$profile" cluster start --apply --change-shape --unqualified-shape; }
mkdir -p "$out" cache/draft-price-kv
rm -rf cache/draft-price/engine && mkdir -p cache/draft-price/engine
sudo -n rm -f cache/draft-price-kv/kv_slots.bin  # every boot begins without saved conversations
git archive "$commit:packages/spark_ds41/spark_ds41" | tar -x -C cache/draft-price/engine || stop "the package of $commit"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
wait_free || stop "less than 110 GiB available"
lists=$(python3 $here/cpu_lists.py) || stop "free memory still waits on the CPUs' own lists: $lists"
drive() { sudo -n nvme smart-log /dev/nvme0 2>/dev/null | grep -iE "^temperature|Thermal Management" | tr -s ' \t' ' ' | tr '\n' ';'; echo; }
{ date -u +%FT%TZ; hostname; uname -r; echo "scripts $(git rev-parse HEAD), engine $commit, profile $profile"; echo "$lists"; drive; } > "$out/summary.txt"
python3 $tools/drive.py "$(ls ~/projects/spark-ds41f/cache/spark-ds41f/engram-264-v1/*-tp1-rank0-*.packed | head -1)" | tee -a "$out/summary.txt"
sudo -n python3 $tools/guard.py --container $own 2.5 40 > "$out/guard.txt" 2>&1 &
guard=$!
engine_start > "$out/start.txt" 2>&1; code=$?; echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    tree=$(git rev-parse "$commit:packages/spark_ds41/spark_ds41")
    runs=$(PYTHONPATH=$CHECK python3 -P -c 'import spark_ds41f; print(spark_ds41f.GIT_NAMES)' | docker exec -i $own python3 - /usr/local/lib/python3.14/dist-packages/spark_ds41)
    echo "package tree of $commit: $tree, in the running engine: $runs" | tee -a "$out/summary.txt"
    [[ $runs == "$tree" ]] || { echo "the engine does not run the package of $commit"; code=1; }
    # The price has to be the arm's own: an overlay that does not act would compare one build with itself.
    want=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["set"]["speculative"]["adaptive_verification_row_cost"])' "$profile")
    got=$(docker inspect $own --format '{{json .Args}} {{json .Config.Cmd}}' | grep -oE 'adaptive_verification_row_cost[^,}]{1,12}' | sort -u)
    echo "$got" >> "$out/summary.txt"
    [[ $got == *":$want" ]] || { echo "the engine was not started with the price $want but with: $got"; code=1; }
fi
since=$(date +%s); running=$(docker ps --format '{{.Names}}' | grep -vx $own)
[[ $code == 0 ]] && python3 "$client" http://127.0.0.1:8000 "$out/client.json" straight,four,copy 2>&1 | tee "$out/client.txt"
others=$({ echo "$running"; docker events --since "$since" --until "$(date +%s)" --filter type=container --filter event=start --format '{{.Actor.Attributes.name}}'; } | sort -u | grep . | paste -sd, )
echo "other containers: ${others:-none}" >> "$out/summary.txt"
docker logs --timestamps $own > "$out/engine.log" 2>&1
grep -E "init engine|startup complete|memory_breakdown|global_slots|Traceback|ERROR|ValueError" "$out/engine.log" | cut -c1-420 | tail -30 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
docker rm $own >> "$out/stop.txt" 2>&1
drive >> "$out/summary.txt"
sleep 1; left=$(pgrep -P $guard) && sudo -n kill $left  # it still waits if the engine did not start
cat "$out/guard.txt" >> "$out/summary.txt"
echo "arm $name done $(date -u +%T), client $(tail -1 "$out/client.txt" 2>/dev/null)"
[[ $code == 0 && $(tail -1 "$out/client.txt" 2>/dev/null) == ok ]]

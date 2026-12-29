#!/usr/bin/env bash
# boot.sh HOLDER END OLD2 [COMMIT]   the index over all positions and one Spark's taller expert tiles in an engine, right after the boots of 2026-12-29-memory-round-two on the same node
#   HOLDER  a word in this node's hold        END   HHMM, UTC: the clients are cut off two minutes before it
#   OLD2    the folder of the boot `old-2`, whose engine is the same without the two changes and which ran the same prompts (client.json of prepare.sh as `first-tokens.json`)
#   COMMIT  whose spark_ds41 runs, by default this checkout's
# Works in ~/index-and-tiles with a container of its own; leaves the hold and all settings alone. The start, the engine's files and the clients are those of that round's boot.sh.
set -uo pipefail
holder=${1:?} end=${2:?} old=$(realpath "${3:?}"); cd "$(dirname "$0")"; here=$PWD; cd "$(git rev-parse --show-toplevel)"; commit=$(git rev-parse "${4:-HEAD}")
work=$HOME/index-and-tiles out=$work/out round=${ROUND:-$HOME/memory-round-two/repo} engine=index-and-tiles image=spark-ds41f:exp-candidate-91-r12 url=http://127.0.0.1:8000
say() { echo "$(date -u +%T) $*" | tee -a "$out/summary.txt"; }
left() { echo $(( $(date -u -d "${end:0:2}:${end:2:2}" +%s) - $(date +%s) - 120 )); }
within() { echo $(( $(left) < $1 ? $(left) : $1 )); }
mkdir -p "$out" cache/engine cache/kv
[[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"$holder"* ]] || { say "the hold does not name $holder"; exit 1; }
[[ -z $(docker ps -q) ]] || { say "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
tools=$round/experiments/2026-12-29-memory-of-middle-prompts
for f in "$tools/marks.py" "$tools/client.py" "$round/experiments/2026-12-29-memory-round-two/tp1.json" "$work/prompts.json"; do [[ -s $f ]] || { say "$f is missing"; exit 1; }; done
# the same profile as old-2, with this folder's paths and name
python3 - "$round/experiments/2026-12-29-memory-round-two/tp1.json" "$here/tp1.local.json" "$PWD" <<'P'
import json, sys
text = open(sys.argv[1]).read().replace("{home}/memory-round-two/repo", sys.argv[3]).replace('"name": "memory-round-two"', '"name": "index-and-tiles"')
profile = json.loads(text); assert profile["set"]["container"]["name"] == "index-and-tiles"
json.dump(profile, open(sys.argv[2], "w"), indent=2)
P
git cat-file -e "HEAD:$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["set"]["upstreams_config"])' "$here/tp1.local.json")" || { say "the profile's lock is not in this checkout"; exit 1; }
printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}]}\n' "$USER" "$(hostname)" > config/nodes-tp1.local.json
sudo -n rm -rf cache/engine cache/kv cache/cold; mkdir -p cache/engine/vllm cache/kv
sudo -n cp -a "$round/cache/cold" cache/cold || exit 1  # the kernels of old-2: only the two changes' own are compiled
git archive "$commit:packages/spark_ds41" spark_ds41 | tar -x -C cache/engine || exit 1
docker run --rm --network none --entrypoint tar $image -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C cache/engine/vllm || exit 1
patch -s -p1 -d cache/engine/vllm < experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/0061-*.patch || exit 1
python3 "$tools/marks.py" cache/engine/spark_ds41/expert_slots/cache.py || exit 1
say "$(hostname), $(uname -r), package of $(git log -1 --format='%h %s' "$commit")"
(while sleep 0.5; do echo "$(date -u +%T) $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; done > "$out/available.txt") & sampler=$!
trap 'kill $sampler 2> /dev/null' EXIT
profile=$here/tp1.local.json
for n in 1 2; do  # new kernels are compiled beside the loaded model, and the memory guard may stop that start
    for _ in {1..90}; do (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )) && break; sleep 2; done
    bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start-$n.txt" 2>&1; code=$?
    say "start $n: exit $code, lowest memory so far $(sort -n -k2 "$out/available.txt" | head -1 | awk '{printf "%.2f GiB at %s", $2 / 1048576, $1}')"
    [[ $code == 0 ]] && break; docker logs --timestamps $engine > "$out/engine-start-$n.log" 2>&1
done
if [[ $code == 0 ]]; then
    for f in indexer moe; do [[ $(docker exec $engine sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/tilelang/$f.py | cut -c1-64) == $(git show "$commit:packages/spark_ds41/spark_ds41/tilelang/$f.py" | sha256sum | cut -c1-64) ]] || { say "the engine runs another $f.py"; code=1; }; done
    date -u +%T > "$out/ready.txt"
    timeout "$(within 360)" python3 "$tools/client.py" $url "$out/client.json" > "$out/client.txt" 2>&1; say "the round's prompts: exit $?"
    mkdir -p cache/client && git archive 917ff6c7bd0 docs | tar -x -C cache/client; git show 46cc49111f1:experiments/2026-12-28-memory-for-experts/client.py > cache/client/client.py
    git show 46cc49111f1:experiments/2026-12-28-one-spark-gains/same.py > cache/client/same.py; git show 46cc49111f1:experiments/2026-12-28-one-spark-gains/results/stack/base-2/client.json > "$out/recorded.json"
    ( cd cache/client && timeout "$(within 480)" python3 client.py $url "$out/speed.json" straight,four ) > "$out/speed.txt" 2>&1; say "one and four requests: exit $?"
    say "against the recorded answers: $(python3 cache/client/same.py "$out/recorded.json" "$out/speed.json" | xargs)"
    timeout "$(within 720)" python3 "$here/client.py" $url "$work/prompts.json" "$out/first-tokens.json" all > "$out/first-tokens.txt" 2>&1; say "first tokens: exit $?"
fi
docker logs --timestamps $engine > "$out/engine.log" 2>&1
say "slots without memory $(grep -c 'stay without memory' "$out/engine.log"), io_uring_submit failed $(grep -c 'io_uring_submit failed' "$out/engine.log"), errors $(grep -cE ' ERROR |Traceback' "$out/engine.log")"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
say "lowest while serving: $(awk -v a="$(cat "$out/ready.txt" 2> /dev/null)" 'a != "" && $1 >= a && (!m || $2 < m) { m = $2; at = $1 } END { printf "%.2f GiB at %s", m / 1048576, at }' "$out/available.txt")"
{ echo "== one and four requests"; python3 "$here/compare.py" "$out/speed.json" "$old/speed.json"; echo "== first tokens"; python3 "$here/compare.py" "$out/first-tokens.json" "$old/first-tokens.json"; } 2>&1 | tee "$out/compare.txt"
say DONE

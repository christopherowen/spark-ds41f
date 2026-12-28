#!/usr/bin/env bash
# One timed boot on this node: boot.sh NAME COMMIT PROFILE GROUPS OUTDIR   (PROFILE: a .json of this folder, without the ending)
# Unpacks COMMIT's spark_ds41 over the image's, starts the engine, runs client.py, keeps the logs and stops the engine.
set -uo pipefail
name=$1 commit=$2 groups=$4 out=$5/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-two-pass-head profile=$here/$3.json
# Without the index (kv_slots.bin) every boot starts with no saved conversations. The engine uses the 128 GiB file they lie in
# (kv_ring_r0.bin) again; node.sh deletes it after the last boot.
rm -rf "$out"; mkdir -p "$out" ~/two-pass-head/kv ~/two-pass-head/times
sudo -n rm -f ~/two-pass-head/kv/kv_slots.bin ~/two-pass-head/times/*
git cat-file -e "$commit" 2> /dev/null || git fetch -q --depth 1 origin "$commit" || exit 1
rm -rf ~/two-pass-head/arm && mkdir -p ~/two-pass-head/arm && git archive "$commit:packages/spark_ds41" spark_ds41 | tar -x -C ~/two-pass-head/arm || exit 1
ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' ~/projects/spark-ds41f/config/nodes.json)
cat > config/nodes-two-pass.local.json <<EOF
{"schema_version": 1, "ssh_user": "$USER", "nodes": [{"name": "$(hostname)", "rank": 0, "management_ip": "${ip:?this node is not in config/nodes.json}", "head": true}]}
EOF
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
echo "$(date -u +%FT%TZ) $name $commit $3" > "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?; echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code != 0 ]]; then  # the first start of new kernels compiles them beside the loaded model, and the memory guard may stop it
    until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
    bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start-2.txt" 2>&1
    code=$?; echo "second start exit $code" | tee -a "$out/summary.txt"
fi
if [[ $code == 0 ]]; then
    python3 $here/client.py http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "expert_pool_timing|init engine|startup complete|memory_breakdown|global_slots|carve-?out" "$out/engine.log" | cut -c1-420 | tail -30 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
cp ~/two-pass-head/times/times.jsonl "$out/head-times.jsonl"
cp ~/two-pass-head/times/steps.jsonl "$out/steps.jsonl" 2> /dev/null
cp ~/two-pass-head/times/prices.jsonl "$out/prices.jsonl" 2> /dev/null
sudo -n rm -f ~/two-pass-head/kv/kv_slots.bin
echo "boot $name done $(date -u +%T), client $(tail -1 "$out/client.txt" 2>/dev/null)"

#!/usr/bin/env bash
# One boot that saves the head's inputs to ~/two-pass-head/inputs: capture.sh OUTDIR
set -uo pipefail
out=$1; cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-two-pass-head profile=$here/capture.json
mkdir -p "$out" ~/two-pass-head/kv ~/two-pass-head/inputs
sudo -n rm -rf ~/two-pass-head/kv/kv_slots.bin ~/two-pass-head/inputs/*
base=3110838d417eda62f04c5a92cdba4a6d224b832d
git cat-file -e $base 2> /dev/null || git fetch -q --depth 1 origin $base || exit 1
rm -rf ~/two-pass-head/base && mkdir -p ~/two-pass-head/base && git archive $base:packages/spark_ds41 spark_ds41 | tar -x -C ~/two-pass-head/base || exit 1
cat > config/nodes-two-pass.local.json <<EOF
{"schema_version": 1, "ssh_user": "$USER", "nodes": [{"name": "$(hostname)", "rank": 0, "management_ip": "127.0.0.1", "head": true}]}
EOF
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?; echo "start exit $code"
if [[ $code == 0 ]]; then
    python3 $here/capture_client.py http://127.0.0.1:8000 ~/two-pass-head/inputs/label 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
sudo -n ls -la ~/two-pass-head/inputs | tail -3

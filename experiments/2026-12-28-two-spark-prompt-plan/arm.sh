#!/usr/bin/env bash
# One boot of both nodes, started on the head node after setup.sh on both: arm.sh NAME off|on|last GROUPS OUTDIR
set -uo pipefail
name=$1 profile=experiments/2026-12-28-two-spark-prompt-plan/$2.json groups=$3
cd "$(git rev-parse --show-toplevel)"
here=$PWD/experiments/2026-12-28-two-spark-prompt-plan
mkdir -p "$4/$name" && out=$(realpath "$4/$name")
peer=$(python3 -c 'import json; n = json.load(open("config/nodes-two-spark-prompt-plan.local.json")); print(n["ssh_user"] + "@" + next(x["management_ip"] for x in n["nodes"] if not x["head"]))')
free='awk "/MemAvailable/{print int(\$2 / 1048576)}" /proc/meminfo'
rm -rf cache/prompt-plan-source && mkdir -p cache/prompt-plan-source
git archive 3110838d417 docs spark_ds41f scripts packages/spark_ds41 | tar -x -C cache/prompt-plan-source || exit 1
for ((i = 0; ; i++)); do  # an engine that was stopped gives its memory back over some seconds
    here_free=$(eval "$free") there_free=$(ssh "$peer" "$free")
    (( here_free >= 110 && there_free >= 110 )) && break
    if (( i >= 100 )); then
        (( here_free >= 105 && there_free >= 105 )) && break
        echo "only $here_free and $there_free GiB are available" | tee "$out/client.txt"; exit 1
    fi
    sleep 2
done
{ date -u +%FT%TZ; git rev-parse HEAD; ssh "$peer" "git -C '$PWD' rev-parse HEAD"; } | tee "$out/summary.txt"
python3 "$here/sample.py" "$out/head.samples" & sampler=$!
ssh "$peer" "exec python3 '$here/sample.py' /tmp/two-spark-prompt-plan.samples" & far=$!
stop() { sleep 6; kill $sampler 2>/dev/null; ssh "$peer" "pkill -f '[t]wo-spark-prompt-plan.samples'"; kill $far 2>/dev/null; }  # samples are written every 5 s
trap stop EXIT
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape --empty-kv-cache > "$out/start.txt" 2>&1
code=$?
echo "start exit $code $(date -u +%T)" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    timeout 1500 python3 "$here/client.py" http://127.0.0.1:8000 cache/prompt-plan-source "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
stop; trap - EXIT
scp -q "$peer:/tmp/two-spark-prompt-plan.samples" "$out/peer.samples"
docker logs --timestamps spark-ds41f-prompt-plan > "$out/head.log" 2>&1
ssh "$peer" docker logs --timestamps spark-ds41f-prompt-plan > "$out/peer.log" 2>&1
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done $(date -u +%T), client $(tail -1 "$out/client.txt" 2>/dev/null)" | tee -a "$out/summary.txt"

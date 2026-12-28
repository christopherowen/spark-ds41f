#!/usr/bin/env bash
# One boot on this node: arm.sh NAME COMMIT|here GROUPS OUTDIR
# Starts the engine with that version of spark_ds41, runs the request client, keeps the log and stops the engine.
set -uo pipefail
name=$1 version=$2 groups=$3; out=$(realpath -m "$4")/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-missing-experts-sooner profile=$here/tp1.json client=experiments/2026-12-28-start-kernels-before-reads/client.py
mkdir -p "$out" cache/sooner-kv
sudo -n rm -f cache/sooner-kv/kv_slots.bin
rm -rf cache/sooner-engine && mkdir -p cache/sooner-engine/spark_ds41
[[ $version == here ]] && version=HEAD
git archive "$version:packages/spark_ds41/spark_ds41" | tar -x -C cache/sooner-engine/spark_ds41 || exit 1
if [[ ${HOST_TIMES:-} ]]; then  # not for timing: notes what the CPU does in every expert layer
    cp $here/host_times.py cache/sooner-engine/spark_ds41/expert_slots/
    printf '\nimport sys\nfrom . import host_times\nhost_times.install(sys.modules[__name__])\n' >> cache/sooner-engine/spark_ds41/expert_slots/cache.py
fi
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
{ date -u +%FT%TZ; echo "$name: spark_ds41 of $(git rev-parse --short=11 "$version")"; } > "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    docker exec spark-ds41f sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/expert_slots/{_reader.c,cache.py} | cut -c1-16 >> "$out/summary.txt"
    python3 "$client" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "expert_pool_timing|init engine|startup complete|memory_breakdown|global_slots" "$out/engine.log" | cut -c1-420 | tail -12 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
date -u +%FT%TZ >> "$out/summary.txt"
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"

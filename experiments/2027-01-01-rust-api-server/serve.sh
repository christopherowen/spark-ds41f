#!/usr/bin/env bash
# serve.sh PROFILE OUTDIR: one start of the engine with PROFILE (tp4-rust, tp4-python, ...), on its head, in the checkout that `cluster sync` put at the same commit on every node of the shape.
# Records the answers (answers.py), the speed (speed.py), the memory on every node and what each process of the engine keeps, then stops the engine. About 7 minutes, on one Spark 20 to 30.
# The nodes' ~/spark-hold.json must name $HOLDER. MORE is a command that runs before the stop, with the URL as its last argument. With ONLY_MORE=1 the answers and the speed are left out. SPEED_S is the time for speed.py, in seconds.
set -uo pipefail
name=$1 out=$(realpath -m "$2")/$1; here=$(cd "$(dirname "$0")" && pwd); cd "$(git -C "$here" rev-parse --show-toplevel)" || exit 1
E=${here#"$PWD/"} profile=${here#"$PWD/"}/$name.json url=http://127.0.0.1:8000
[[ -e $out ]] && { echo "$out is there from before"; exit 1; }
mapfile -t nodes < <(python3 -c '
import json, sys
from spark_ds41f.config import read_cluster
nodes = json.load(open(read_cluster(sys.argv[1]).get("nodes_config", "config/nodes.json")))["nodes"]
print(*(n["name"] for n in sorted(nodes, key=lambda n: n["rank"])), sep="\n")' "$profile")
[[ ${nodes[0]:-} == "$(hostname)" ]] || { echo "run this on ${nodes[0]:-the head}"; exit 1; }
on() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$1" "${@:2}"; }
for h in "${nodes[@]}"; do
    on $h "grep -qF '${HOLDER:?}' ~/spark-hold.json && [ -z \"\$(docker ps -q)\" ] && [ ! -e ~/spark-request.json ]" || { echo "$h: not held by $HOLDER, asked for, or a container runs"; exit 1; }
    [[ $name != *rust* ]] || on $h 'test -x ~/rust-api/vllm-rs' || { echo "$h has no vllm-rs"; exit 1; }
    on $h 'for i in $(seq 90); do [ $(awk "/MemAvailable/{print \$2}" /proc/meminfo) -gt $((108 * 1048576)) ] && exit 0; sleep 2; done; exit 1' || { echo "$h: less than 108 GiB available"; exit 1; }
done
mkdir -p "$out"; echo "$(date -u +%FT%TZ) $name at $(git rev-parse HEAD)" | tee "$out/summary.txt"
watch='while sleep 0.5; do awk -v t=$(date +%s.%1N) "/MemAvailable/{m=\$2}/SwapTotal/{s=\$2}/SwapFree/{f=\$2}/^ *count:/{c+=\$2; if (\$2>x) x=\$2}END{print t,m,s-f,c*64,x*64}" /proc/meminfo /proc/zoneinfo; done'  # KiB: available, swapped, free but on the lists of the CPUs, the longest of these lists
for h in "${nodes[@]}"; do timeout 2400 ssh -n -o BatchMode=yes $h "$watch" > "$out/$h.memory" & pids+=($!); done
bin/spark --cluster-config "$profile" cluster start --apply --change-shape --unqualified-shape > "$out/start.txt" 2>&1; code=$?
echo "start exit $code $(date -u +%T)" | tee -a "$out/summary.txt"
container=$(docker ps --format '{{.Names}}' | head -1)
processes() { # what the processes of the engine keep on the head, MiB
    for pid in $(docker top "$container" -eo pid 2> /dev/null | tail -n +2); do
        sudo -n awk -v pid=$pid -v name="$(ps -o args= -p $pid | cut -c1-60)" '/^Pss_Anon/{a=$2}/^Anonymous/{b=$2}/^Rss/{r=$2}END{if(b>5000)printf "%8.0f MiB of its own, %8.0f MiB resident  %s  %s\n",b/1024,r/1024,pid,name}' /proc/$pid/smaps_rollup 2> /dev/null
    done
}
low() { for h in "${nodes[@]}"; do awk -v h=$h -v a=$1 '$1>=a&&(!l||$2<l){l=$2}END{printf "%s %.2f  ",h,l/1048576}' "$out/$h.memory"; done; echo; }
if [[ $code == 0 ]]; then
    served=$(date +%s)
    echo "--- processes after the start" | tee -a "$out/summary.txt"; processes | tee -a "$out/summary.txt"
    [[ -n ${ONLY_MORE:-} ]] || {
    timeout 700 python3 "$here/answers.py" ask $url "$out/answers.json" experiments/2026-09-25-vision/fixtures > "$out/answers.txt" 2>&1; echo "answers exit $? $(date -u +%T)" | tee -a "$out/summary.txt"
    timeout ${SPEED_S:-$([[ $name == tp1* ]] && echo 1500 || echo 700)} python3 "$here/speed.py" $url "$out/speed.json" docs 2>&1 | tee "$out/speed.txt"
    }
    curl -s $url/metrics | grep -E "^vllm:" > "$out/metrics.txt"
    if [[ -n ${MORE:-} ]]; then timeout 1200 bash -c "$MORE $url" 2>&1 | tee "$out/more.txt"; m=${PIPESTATUS[0]}; echo "more exit $m $(date -u +%T)" | tee -a "$out/summary.txt"; [[ $m == 0 ]] || code=3; fi
    [[ -n $(docker ps -q) ]] || { echo "the engine stopped by itself: $(docker inspect -f '{{.State.ExitCode}} {{.State.FinishedAt}}' "$container" 2> /dev/null)" | tee -a "$out/summary.txt"; code=4; }
    echo "--- processes at the end" | tee -a "$out/summary.txt"; processes | tee -a "$out/summary.txt"
    echo "lowest available GiB since serving: $(low $served)" | tee -a "$out/summary.txt"
fi
echo "lowest available GiB in all: $(low 0)" | tee -a "$out/summary.txt"
[[ -z $container ]] || docker logs --timestamps "$container" > "$out/head.log" 2>&1
grep -hE "Traceback|ERROR|panicked|Launching Rust" "$out/head.log" | cut -c1-300 | head -12
bin/spark --cluster-config "$profile" cluster stop --apply --remove --parallel > "$out/stop.txt" 2>&1 || tail -n 5 "$out/stop.txt"
kill "${pids[@]}" 2> /dev/null; wait 2> /dev/null
echo "$(date -u +%T) $name done, exit $code"; exit $code

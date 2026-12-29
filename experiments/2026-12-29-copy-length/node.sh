#!/usr/bin/env bash
# node.sh HOLDER ENGINE [BOOT...]   One round on one dgx node: starts that compile, the boots, the comparison, where the time went.
#   HOLDER  a part of the `holder` in ~/spark-hold.json under which this may run      ENGINE  the commit whose spark_ds41 runs, in all arms
# First round, about 1 h 25 min:  copy15-1 copy24-1 copy30-1 copy30-2 copy24-2 copy15-2       Second, only if needed, 45 min:  copy20-1 plain-1 plain-2 copy20-2
# Waits up to three hours for the hold and an empty node. LAST=0255: no boot starts after 02:55 UTC. Stops when an answer is not the first boot's
# (every request has temperature 0). Stays with the hold it found: refreshes its heartbeat, never removes it. ~/copy-length/stop, a request for the
# node or somebody else's hold on it, here or on dgx1, stops before the next boot; so does a restart of the node, because boots before and after it are not compared. What has finished is not run again. Start:
#   mkdir -p ~/copy-length && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-longer-copies-on-round-seven \
#     && git show FETCH_HEAD:experiments/2026-12-29-copy-length/node.sh > ~/copy-length/node.sh \
#     && setsid -f bash ~/copy-length/node.sh HOLDER ENGINE > ~/copy-length/node.txt 2>&1 < /dev/null
set -uo pipefail
export holder=$1; engine=$2; shift 2
work=~/copy-length main=~/projects/spark-ds41f repo=~/projects/copy-length out=~/copy-length/runs
here=experiments/2026-12-29-copy-length tools=experiments/2026-12-28-pair-counts-by-row
(( $# )) || set -- copy15-1 copy24-1 copy30-1 copy30-2 copy24-2 copy15-2
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
mine() { [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *"$holder"* ]]; }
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
for i in {1..540}; do mine && [[ -z $(docker ps -q) ]] && break; sleep 20; done
mine || stop "the hold does not name $holder"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
[[ $(getconf PAGESIZE) == 65536 ]] || stop "this node has other pages than the profile"
(( $(ls $main/cache/spark-ds41f/engram-*/*-tp1-rank0-*.packed 2>/dev/null | wc -l) >= 2 )) || stop "one Spark's Engram rows are missing"
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) > 56 )) || stop "less than 56 GiB of the disk are free"
mkdir -p $out
[[ -d $repo/.git ]] || { git clone -q --shared --no-checkout $main $repo && git -C $repo remote set-url origin "$(git -C $main remote get-url origin)"; } || stop "the checkout"
cd $repo && git fetch -q origin exp/2026-12-29-longer-copies-on-round-seven && git checkout -q --detach FETCH_HEAD || stop "the checkout"
$tools/setup.sh "$engine" || stop "the node map"
heartbeat() {
    while mine; do
        python3 - <<'P'
import fcntl, json, os, time
from pathlib import Path
hold = Path.home() / "spark-hold.json"
with open(Path.home() / "spark-hold.lock", "a") as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    found = json.loads(hold.read_text())
    if os.environ["holder"] in found["holder"]:
        found["heartbeat"] = time.strftime("%FT%TZ", time.gmtime())
        new = hold.with_name(f"spark-hold.json.{os.getpid()}"); new.write_text(json.dumps(found, indent=2) + "\n"); os.replace(new, hold)
P
        sleep 120
    done
}
heartbeat > /dev/null 2>&1 & heart=$!; trap 'kill $heart 2>/dev/null' EXIT
echo "$(date -u +%T) at $(git log --oneline -1), engine $engine"
[[ -e $out/node-start.txt ]] || start_id > $out/node-start.txt
have=()
for boot in "$@"; do
    [[ $(cut -d, -f2 $out/node-start.txt) == "$(start_id | cut -d, -f2)" ]] || stop "the node was restarted since the first boot: move $out aside and begin again"
    [[ $(tail -1 "$out/$boot/client.txt" 2>/dev/null) == ok ]] && { have+=("$boot"); continue; }
    [[ ! -e $work/stop ]] || stop "asked to, before $boot"
    mine || stop "the hold names somebody else, before $boot"
    asked && stop "a request or a hold, before $boot"
    [[ -z ${LAST:-} ]] || (( 10#$(date -u +%H%M) < 10#$LAST )) || stop "after $LAST UTC, before $boot"
    kind=${boot%-*}; [[ $kind == plain ]] && kind=copy15
    if [[ ! -e $out/$kind-compiled ]]; then  # another number of drafts is another set of kernels; compiling lowers the free memory of its start
        $here/arm.sh "$kind-compile" "$engine" $out compile < /dev/null; touch $out/$kind-compiled
    fi
    echo "$(date -u +%T) $boot"
    $here/arm.sh "$boot" "$engine" $out < /dev/null || stop "$boot"
    have+=("$boot")
    python3 $here/compare.py --answers $out "${have[0]}" "$boot" || stop "$boot answers otherwise than ${have[0]}"
done
python3 $here/compare.py $out "${have[@]}" | tee $out/compare.txt
python3 $here/why.py $out "${have[@]}" | tee $out/why.txt
echo "ALL DONE $(date -u +%T)"

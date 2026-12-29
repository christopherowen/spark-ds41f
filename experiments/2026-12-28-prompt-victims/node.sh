#!/usr/bin/env bash
# node.sh [BOOT...]   All of it on one dgx node: the unit tests, one Spark's Engram rows if they are missing, the boots, the comparison.
# Without arguments: without-1 with-1 with-2 without-2, about 1 h 45 min with a first writing of the rows. Afterwards `halved-1 weighted-1`.
#   without   the stack before the three changes, exp/2026-12-28-idle-reads-after-an-answer
#   halved    and pair counts halved every 8,192 rows, exp/2026-12-28-pair-counts-8192-rows
#   weighted  and the lower weight of a prompt's experts, exp/2026-12-28-prompt-experts-weight
#   with      and the prompt's own order of victims, exp/2026-12-28-prompt-victims
#   beside    and likely experts read beside each step, exp/2026-12-29-reads-beside-steps
# Waits up to three hours until the hold names prompt-victims and no container runs. LAST=0255: no boot starts after 02:55 UTC. Stops when a boot
# answers anything otherwise than the first one: every request has temperature 0; ANSWERS=any goes on.
# ~/spark-hold.json has to name prompt-victims; its heartbeat is refreshed while that is so, and the hold stays at the end. Works in a
# checkout and a container of its own. What has finished is not run again. ~/prompt-victims/stop stops before the next boot. Start:
#   mkdir -p ~/prompt-victims && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-28-prompt-victims \
#     && git show FETCH_HEAD:experiments/2026-12-28-prompt-victims/node.sh > ~/prompt-victims/node.sh \
#     && setsid -f bash ~/prompt-victims/node.sh > ~/prompt-victims/node.txt 2>&1 < /dev/null
set -uo pipefail
declare -A version=([without]=5aff3c52cf7 [halved]=602feeb9b19 [weighted]=840ec68f5be [with]=8262b18c686 [beside]=df987c886f5)
work=~/prompt-victims main=~/projects/spark-ds41f repo=~/projects/prompt-victims out=~/prompt-victims/runs
here=experiments/2026-12-28-prompt-victims tools=experiments/2026-12-28-pair-counts-by-row image=spark-ds41f:exp-candidate-91-r12
(( $# )) || set -- without-1 with-1 with-2 without-2
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
mine() { [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *prompt-victims* ]]; }
room() { df --output=avail -BG ~ | tail -1 | tr -dc 0-9; }
rows() { ls $main/cache/spark-ds41f/engram-264-v1/*-tp1-rank0-*.packed 2>/dev/null | wc -l; }
finished() { tail -n 1 "$out/$1" 2>/dev/null | grep -q "^exit 0"; }
for i in {1..540}; do mine && [[ -z $(docker ps -q) ]] && break; sleep 20; done
mine || stop "the hold does not name prompt-victims"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
echo "$(date -u +%T) the node is free"
[[ $(getconf PAGESIZE) == 65536 ]] || stop "this node has other pages than the profile"
docker image inspect $image > /dev/null 2>&1 || stop "$image is not on this node"
mkdir -p $out
[[ -d $repo/.git ]] || { git clone -q --shared --no-checkout $main $repo && git -C $repo remote set-url origin "$(git -C $main remote get-url origin)"; } || stop "the checkout"
cd $repo && git fetch -q origin exp/2026-12-29-reads-beside-steps && git checkout -q --detach FETCH_HEAD || stop "the checkout"
$tools/setup.sh "${version[@]}" || stop "the node map"
heartbeat() {
    while mine; do
        python3 - <<'P'
import fcntl, json, os, time
from pathlib import Path
hold = Path.home() / "spark-hold.json"
with open(Path.home() / "spark-hold.lock", "a") as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    found = json.loads(hold.read_text())
    if "prompt-victims" in found["holder"]:
        found["heartbeat"] = time.strftime("%FT%TZ", time.gmtime())
        new = hold.with_name(f"spark-hold.json.{os.getpid()}"); new.write_text(json.dumps(found, indent=2) + "\n"); os.replace(new, hold)
P
        sleep 120
    done
}
heartbeat > /dev/null 2>&1 & heart=$!; trap 'kill $heart 2>/dev/null' EXIT
echo "$(date -u +%T) at $(git log --oneline -1), $(room) GiB free"

if ! finished tests-with.txt; then
    $here/tests.sh "${version[with]}" $out/tests-with; echo "exit $?" > $out/tests-with.txt
    finished tests-with.txt || stop "the unit tests, see $out/tests-with"
fi
if (( $(rows) < 2 )); then
    (( $(room) > 260 )) || stop "one Spark's Engram rows are missing, and only $(room) GiB are free"
    echo "$(date -u +%T) a start that writes one Spark's Engram rows, 196 GiB"
    $here/arm.sh prepare "${version[without]}" $out prepare < /dev/null && (( $(rows) >= 2 )) || stop "it failed, see $out/prepare"
    sleep 420  # the drive is slow after a large write
fi
(( $(room) > 56 )) || stop "only $(room) GiB of the disk are free"
for boot in "$@"; do
    kind=${boot%-*}; [[ -n ${version[$kind]:-} ]] || stop "no version $kind"
    [[ $(tail -1 "$out/$boot/client.txt" 2>/dev/null) == ok ]] && continue
    [[ ! -e $work/stop ]] || stop "asked to, before $boot"
    mine || stop "the hold names somebody else, before $boot"
    [[ -z ${LAST:-} ]] || (( 10#$(date -u +%H%M) < 10#$LAST )) || stop "after $LAST UTC, before $boot"
    if [[ $kind == halved || $kind == weighted || $kind == beside ]] && ! finished tests-$kind.txt; then
        $here/tests.sh "${version[$kind]}" $out/tests-$kind pool fast; echo "exit $?" > $out/tests-$kind.txt
        finished tests-$kind.txt || { echo "$boot not booted: the tests of $kind failed"; continue; }
    fi
    echo "$(date -u +%T) $boot ${version[$kind]}"
    $here/arm.sh "$boot" "${version[$kind]}" $out < /dev/null || stop "$boot"
    [[ $boot == without-1 ]] || python3 $here/compare.py --answers $out without-1 "$boot" || [[ ${ANSWERS:-} == any ]] || stop "$boot answers otherwise than without-1"
done
have=(); for boot in without-1 with-1 with-2 without-2 halved-1 weighted-1 beside-1 beside-2; do [[ $(tail -1 "$out/$boot/client.txt" 2>/dev/null) == ok ]] && have+=("$boot"); done
python3 $here/compare.py $out "${have[@]}" > $out/compare.txt; cat $out/compare.txt
echo "ALL DONE $(date -u +%T)"

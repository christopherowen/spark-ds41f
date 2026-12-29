#!/usr/bin/env bash
# pair.sh   One boot each of the proven branch without and with the prompt's order of victims, on one dgx node: about 72 minutes, and 3 more if kernels have to be compiled.
# Then one shorter boot each, the other way round, with four copying requests only (client.py ... copies). BOOTS="base-1 victims-1" leaves them out: 52 minutes.
#   base     f56dd19caed, exp/2026-12-29-proven-for-candidate-91
#   victims  2fe5b7949ad, exp/2026-12-29-prompt-victims-for-candidate-91
# Waits up to five hours until the hold names prompt-victims and no container runs. LAST=0555: no boot starts after 05:55 UTC. Stops when an answer differs, and
# says whether the thread for idle times was alive to the end. Refreshes the heartbeat, leaves the hold as it is. Results in ~/prompt-victims/pair. Start:
#   mkdir -p ~/prompt-victims && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-28-prompt-victims \
#     && git show FETCH_HEAD:experiments/2026-12-28-prompt-victims/pair.sh > ~/prompt-victims/pair.sh \
#     && setsid -f bash ~/prompt-victims/pair.sh > ~/prompt-victims/pair.txt 2>&1 < /dev/null
set -uo pipefail
declare -A version=([base]=f56dd19caed [victims]=2fe5b7949ad)
main=~/projects/spark-ds41f repo=~/projects/prompt-victims out=~/prompt-victims/pair
here=experiments/2026-12-28-prompt-victims tools=experiments/2026-12-28-pair-counts-by-row
export PROFILE=$here/engine-5640.json
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
mine() { [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *prompt-victims* ]]; }
for i in {1..900}; do mine && [[ -z $(docker ps -q) ]] && break; sleep 20; done
mine || stop "the hold does not name prompt-victims"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
[[ $(getconf PAGESIZE) == 65536 ]] || stop "this node has other pages than the profile"
docker image inspect spark-ds41f:exp-candidate-91-r12 > /dev/null 2>&1 || stop "the r12 image is not on this node"
(( $(ls $main/cache/spark-ds41f/engram-264-v1/*-tp1-rank0-*.packed 2>/dev/null | wc -l) >= 2 )) || stop "one Spark's Engram rows are missing"
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) > 56 )) || stop "less than 56 GiB of the disk are free"
mkdir -p $out
[[ -d $repo/.git ]] || { git clone -q --shared --no-checkout $main $repo && git -C $repo remote set-url origin "$(git -C $main remote get-url origin)"; } || stop "the checkout"
cd $repo && git fetch -q origin exp/2026-12-28-prompt-victims exp/2026-12-29-prompt-victims-for-candidate-91 && git checkout -q --detach origin/exp/2026-12-28-prompt-victims || stop "the checkout"
$tools/setup.sh "${version[@]}" || stop "the node map"
heartbeat() {
    while mine; do
        python3 - <<'H'
import fcntl, json, os, time
from pathlib import Path
hold = Path.home() / "spark-hold.json"
with open(Path.home() / "spark-hold.lock", "a") as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    found = json.loads(hold.read_text())
    if "prompt-victims" in found["holder"]:
        found["heartbeat"] = time.strftime("%FT%TZ", time.gmtime())
        new = hold.with_name(f"spark-hold.json.{os.getpid()}"); new.write_text(json.dumps(found, indent=2) + "\n"); os.replace(new, hold)
H
        sleep 120
    done
}
heartbeat > /dev/null 2>&1 & heart=$!; trap 'kill $heart 2>/dev/null' EXIT
echo "$(date -u +%T) at $(git log --oneline -1)"
# The error line of the thread for idle times, exp/2026-12-29-idle-thread-error-on-proven: its test alone, about a minute, before the boots.
[[ -e $out/tests-idle/summary.txt ]] || { git fetch -q origin exp/2026-12-29-idle-thread-error-on-proven; $here/tests.sh 9e62dfee5ad $out/tests-idle idle || echo "the test of the error line FAILED, the boots go on"; }
for boot in ${BOOTS:-base-1 victims-1 victims-2 base-2}; do
    kind=${boot%-*}; [[ $boot == *-2 ]] && export GROUPS_OF_CLIENT=copies
    [[ $(tail -1 "$out/$boot/client.txt" 2>/dev/null) == ok ]] && continue
    for try in 1 2; do  # the first start of a build may compile kernels, and compiling lowers the free memory of that start
        mine || stop "the hold names somebody else, before $boot"
        [[ -z ${LAST:-} ]] || (( 10#$(date -u +%H%M) < 10#$LAST )) || stop "after $LAST UTC, before $boot"
        echo "$(date -u +%T) $boot ${version[$kind]}, start $try"
        $here/arm.sh "$boot" "${version[$kind]}" $out < /dev/null && break
        [[ $try == 1 ]] && ! grep -q "start exit 0" "$out/$boot/summary.txt" || stop "$boot"
        cp -r "$out/$boot" "$out/$boot-start-$try"
    done
    echo "$boot: $(grep -c 'io_uring_submit failed' "$out/$boot/engine.log") failed submits, $(grep -c Traceback "$out/$boot/engine.log") tracebacks"
    [[ $boot != victims-1 ]] || python3 $here/compare.py --answers $out base-1 victims-1 || stop "victims-1 answers otherwise than base-1"
    [[ $boot != victims-1 ]] || python3 $here/compare.py $out base-1 victims-1 | tee $out/compare.txt
    [[ $boot == base-1 ]] || python3 $here/copies.py $out base-1 victims-1 victims-2 base-2 | tee $out/copies.txt
    [[ ${PIPESTATUS[0]} == 0 ]] || stop "copied answers differ"
done
echo "ALL DONE $(date -u +%T)"

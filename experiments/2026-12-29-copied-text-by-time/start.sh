#!/usr/bin/env bash
# start.sh   on dgx4, when nobody else has the node: takes a hold of its own, runs the unit tests that are still owed for 78aa1eeda33 (about 4 minutes), moves a base of before the last restart aside, then runs boots.sh (six boots and the pass with the
# logger, about 100 minutes) with yield.sh beside it, which removes the hold at the end. From a copy outside the checkout; the command is in HANDOFF.md.
set -uo pipefail
say() { echo "$(date -u +%T) $*"; }
here=experiments/2026-12-29-copied-text-by-time work=~/prompt-victims runs=~/prompt-victims/names
text=$(cat ~/spark-request.json 2> /dev/null)
[[ -z $text || ( $text == *rework-921-923-32* && $text == *2026-11-06T20:29:12Z* ) ]] || { say "STOP: a request on this node"; exit 1; }
for file in spark-request spark-hold; do
    text=$(timeout 15 ssh -o BatchMode=yes dgx1 "cat ~/$file.json 2> /dev/null; true") || { say "STOP: dgx1 does not answer"; exit 1; }
    [[ -n $text && ( $text == *$(hostname)* || $text == *'"all'* || $text != *dgx[1-4]* ) ]] && { say "STOP: $file.json on dgx1"; exit 1; }
done
[[ -z $(docker ps -q) ]] || { say "STOP: a container runs"; exit 1; }
hold() { python3 - "$1" "$(hostname)" <<'H'
import fcntl, json, os, sys, time
from pathlib import Path
path, stamp = Path.home() / "spark-hold.json", lambda s=0: time.strftime("%FT%TZ", time.gmtime(time.time() + s))
with open(Path.home() / "spark-hold.lock", "a") as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    if sys.argv[1] == "remove":
        if path.exists() and json.loads(path.read_text())["holder"].startswith("one-spark tests: prompt-victims"): path.unlink()
        sys.exit()
    if path.exists(): sys.exit("there is a hold already: " + path.read_text())
    new = path.with_name(f"spark-hold.json.{os.getpid()}")
    new.write_text(json.dumps(dict(holder="one-spark tests: prompt-victims series", nodes=[sys.argv[2]], since=stamp(), expected_end=stamp(115 * 60), heartbeat=stamp(),
        rule="six timed boots of one Spark; no other work on this node; a request on dgx1 ends the series after its running boot", at_the_end="remove this file and start nothing"), indent=2) + "\n")
    os.replace(new, path)
H
}
hold take || { say "STOP: the hold"; exit 1; }
give_up() { say "STOP: $*"; hold remove; exit 1; }
say "node started $(uptime -s), kernel $(uname -r)"
cd ~/projects/prompt-victims && [[ -z $(git status --porcelain) ]] || give_up "the checkout"
git fetch -q origin exp/2026-12-29-copied-text-by-time exp/2026-12-29-prompt-victims-last-step exp/2026-12-29-rounds-four-to-six exp/2026-12-29-contiguous-memory \
    && git checkout -q --detach origin/exp/2026-12-29-copied-text-by-time || give_up "git"
mkdir -p $work/blocks && for f in free_blocks_logger.py slow_steps.py; do
    git show origin/exp/2026-12-29-contiguous-memory:experiments/2026-12-29-contiguous-memory/$f > $work/blocks/$f || give_up "the logger"; done
if [[ -d $runs/base-1 ]] && ! grep -qF "$(cat /proc/sys/kernel/random/boot_id)" $runs/base-1/summary.txt; then
    [[ ! -e $runs/before-restart-1 ]] && mv $runs/base-1 $runs/before-restart-1 || give_up "base-1 is of before the restart"; fi
cp $here/boots.sh $work/names.sh; cp $here/yield.sh $work/yield.sh
out=$work/tests-$(date -u +%H%M) m=tests/kernels/moe; mkdir -p $out
CPUS=0-19 bash experiments/2026-12-29-proven-for-candidate-91/unit.sh $out/rows 78aa1eeda33 $m/test_prompt_victims.py $m/test_expert_first_fill.py $m/test_expert_pool_fast_decode.py $m/test_expert_pool_optimizations.py \
    $m/test_expert_pool_prefill_plan.py $m/test_expert_pool_moves.py $m/test_expert_idle_reads.py $m/test_copied_text.py > $out/rows.txt 2>&1; code=$?
say "unit tests of 78aa1eeda33: exit $code, $out"; tail -4 $out/rows.txt
[[ $code == 0 ]] || give_up "the unit tests of the arm rows"
setsid -f bash -c 'sleep 20; exec bash ~/prompt-victims/yield.sh "$HOME/prompt-victims/names.sh"' > $work/yield.txt 2>&1 < /dev/null  # it looks for the running series, so that begins first
NAMES=1f291b6143a exec bash $work/names.sh

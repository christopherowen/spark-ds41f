#!/usr/bin/env bash
# closing.sh CANDIDATE BEST   The last check before a candidate is said to have everything: our best build, commit BEST, against commit CANDIDATE on one node, two starts each: best, candidate, candidate, best.
# About 100 minutes. Accepted when no group is slower than best and every answer is the same (accept.py). Set HOLD to a word of the holder in the node's hold, END to the UTC time by which all must be over,
# and W to a folder with room (default ~/gap-closing). $W/prompts.json must be there: made as the README says, or the recorded one (sha256 in accept.py's record of the runs).
# Both run in the candidate's own image, which has to be on the node: the candidate with the package inside it, best with its own package mounted. build.sh stops where that would not be the same code.
# $W/between.sh, if there, runs after the second counted start, when no engine runs. closing-plan.md says what each side holds and what is expected.
set -uo pipefail; export W=${W:-$HOME/gap-closing} HOLD=${HOLD:?a word of the holder} END=${END:?the UTC time by which all must be over, like 2026-12-29T10:30:00Z}
source "$(dirname "$0")/common.sh"; commit=${1:?CANDIDATE} best=${2:?BEST}; main=${MAIN:-$HOME/projects/spark-ds41f}
hold_is_ours; nothing_runs
[[ -s $W/prompts.json ]] || stop "no $W/prompts.json"
[[ -x $W/venv/bin/python3 ]] || { python3 -m venv $W/venv && $W/venv/bin/pip -q install tokenizers==0.23.3; } || stop "no venv"
ls $main/cache/spark-ds41f/engram-*/*-tp1-rank0-*.packed > /dev/null 2>&1 || stop "one Spark's Engram files are missing: a first start would write 196 GiB"
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) > 60 )) || stop "less than 60 GiB of disk free"
(( $(date +%s) + 105 * 60 < $(date -d "$END" +%s) )) || stop "105 minutes do not fit before $END"
tokenizer=$(ls ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*/tokenizer.json 2> /dev/null | head -1); tokenizer=${TOKENIZER:-$tokenizer}; [[ -s $tokenizer ]] || stop "set TOKENIZER to the checkpoint's tokenizer.json"
git -C $main fetch -q origin || stop fetch
git -C $main cat-file -e "$best^{commit}" && git -C $main cat-file -e "$commit^{commit}" || stop "a commit is missing"
image=$(git -C $main show "$commit:experiments/2026-12-27-candidate-91/tp1.json" | jq -r .set.container.image) || stop "no profile in $commit"
docker image inspect "$image" > /dev/null 2>&1 || stop "$image is not on this node"
IMAGE=$image bash $HERE/build.sh best "$best" || exit 1; IMAGE=$image bash $HERE/build.sh candidate "$commit" || exit 1
tail -1 $LOGS/progress.txt | grep -q "candidate READY.*package of the image" || stop "the candidate would not run the package of its own image"
up=$(uptime -s); say "node up since $up"; bash $HERE/memory_state.sh $W/memory-before; bash $HERE/run.sh best-0 candidate-0 best-1 candidate-1 || exit 1
[[ -x $W/between.sh ]] && { "$W/between.sh" > $W/between.txt 2>&1; say "between.sh exit $?"; nothing_runs; }
export REFERENCE_TEMP=${REFERENCE_TEMP:-$(grep -m1 -oE "temperature : [0-9]+" $OUT/best-1/summary.txt | grep -oE "[0-9]+")}
[[ $(uptime -s) == "$up" ]] || stop "the node restarted in between: both builds have to run after the same restart"
bash $HERE/run.sh candidate-2 best-2 || exit 1
$W/venv/bin/python3 $HERE/compare.py $OUT "$tokenizer" best candidate | tee $W/table.txt; python3 $HERE/steps.py $OUT best candidate > $W/steps.txt
python3 $HERE/accept.py $W/table.txt $OUT best candidate | tee $W/accepted.txt

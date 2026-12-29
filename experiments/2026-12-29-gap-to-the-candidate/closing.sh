#!/usr/bin/env bash
# closing.sh COMMIT   The last check before a candidate is said to have everything: the best test build against COMMIT on one node, two starts each: best, candidate, candidate, best.
# About 100 minutes. Accepted when no group is slower than best and every answer is the same (accept.py). Set HOLD to a word of the holder in the node's hold, END to the UTC time by which all must be over,
# and W to a folder with room (default ~/gap-closing). $W/prompts.json must be there: made as the README says, or the recorded one (sha256 in accept.py's record of the runs).
# The candidate runs in its own image if the node has it, else in r12's image with its package and the two tokenizer files mounted; build.sh stops where that would not be the same code.
set -uo pipefail; export W=${W:-$HOME/gap-closing} HOLD=${HOLD:?a word of the holder} END=${END:?the UTC time by which all must be over, like 2026-12-29T10:30:00Z}
source "$(dirname "$0")/common.sh"; commit=${1:?COMMIT}; main=${MAIN:-$HOME/projects/spark-ds41f}
hold_is_ours; nothing_runs
[[ -s $W/prompts.json ]] || stop "no $W/prompts.json"
[[ -x $W/venv/bin/python3 ]] || { python3 -m venv $W/venv && $W/venv/bin/pip -q install tokenizers==0.23.3; } || stop "no venv"
ls $main/cache/spark-ds41f/engram-*/*-tp1-rank0-*.packed > /dev/null 2>&1 || stop "one Spark's Engram files are missing: a first start would write 196 GiB"
(( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) > 60 )) || stop "less than 60 GiB of disk free"
(( $(date +%s) + 105 * 60 < $(date -d "$END" +%s) )) || stop "105 minutes do not fit before $END"
tokenizer=$(ls ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*/tokenizer.json 2> /dev/null | head -1); tokenizer=${TOKENIZER:-$tokenizer}; [[ -s $tokenizer ]] || stop "set TOKENIZER to the checkpoint's tokenizer.json"
git -C $main fetch -q origin || stop fetch
bash $HERE/build.sh best 445c3f4be4d tokenizer 5904 563 1148313600 || exit 1
image=$(git -C $main show "$commit:experiments/2026-12-27-candidate-91/tp1.json" | jq -r .set.container.image) || stop "no profile in $commit"
if docker image inspect "$image" > /dev/null 2>&1; then IMAGE=$image bash $HERE/build.sh candidate "$commit" || exit 1
else IMAGE_LOCK=experiments/2026-12-29-memory-on-one-cpu/r12.lock.json bash $HERE/build.sh candidate "$commit" tokenizer || exit 1; fi
bash $HERE/run.sh best-0 candidate-0 best-1 candidate-1 candidate-2 best-2 || exit 1
$W/venv/bin/python3 $HERE/compare.py $OUT "$tokenizer" best candidate | tee $W/table.txt; python3 $HERE/steps.py $OUT best candidate > $W/steps.txt
python3 $HERE/accept.py $W/table.txt $OUT best candidate | tee $W/accepted.txt

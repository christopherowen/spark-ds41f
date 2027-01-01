#!/usr/bin/env bash
# Create a small Git worktree: everything but the recorded outputs of old experiments.
#   scripts/new-worktree.sh NAME BRANCH [BASE]
# NAME is the folder under worktrees/ beside the main checkout. BRANCH is checked out when it
# exists (here or on origin) and created from BASE (default origin/main) when it does not.
#
# Left out are the receipts/, bundles/, runs*/, overlay/ and hardware/ folders that exist under
# experiments/ in that commit, each by name: an experiment added later is never left out. They
# stay in Git and in every commit. Bring one experiment back, from inside the worktree:
#   git sparse-checkout add '/experiments/YYYY-MM-DD-short-name/**'
set -euo pipefail

[ $# -ge 2 ] && [ $# -le 3 ] || { sed -n '2,5s/^# \{0,1\}//p' "$0" >&2; exit 2; }
name=$1 branch=$2 base=${3:-origin/main}
outputs='receipts|bundles|runs[^/]*|overlay|hardware'
# Recorded outputs that tests or lab specs read. A test that fails on a missing file under
# experiments/ needs its folder here.
keep='/experiments/2026-09-29-determinism/**
/experiments/2026-10-19-memory-placement/**
/experiments/2026-10-22-spark-ds41f-1022/**
/experiments/2026-10-23-next-release/**
/experiments/2026-10-26-spark-ds41f-candidate/candidate-50/receipts/rework/pr-1009-r1/**
/experiments/2026-11-04-lossless-memory/runs/functional-reference-*'

cd "$(dirname "${BASH_SOURCE[0]}")"
path=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/worktrees/$name
[ ! -e "$path" ] || { echo "$path exists already" >&2; exit 1; }

if git show-ref --verify --quiet "refs/heads/$branch"; then
  git worktree add --quiet --no-checkout "$path" "$branch"
elif git show-ref --verify --quiet "refs/remotes/origin/$branch"; then
  git worktree add --quiet --no-checkout --track -b "$branch" "$path" "origin/$branch"
else
  git worktree add --quiet --no-checkout --no-track -b "$branch" "$path" "$base"
fi

# Half made, the worktree would look as if every file had been deleted.
trap 'cd "$path/.." && git worktree remove --force "$path"' ERR
cd "$path"
{
  echo '/*'
  git ls-tree -r -d --name-only HEAD experiments |
    awk -v last="/($outputs)\$" -v inside="/($outputs)/" '$0 ~ last && $0 !~ inside {print "!/" $0 "/"}'
  echo "$keep"
  echo "/experiments/${branch##*/}/**"  # the branch's own experiment, when it is named after it
} | git sparse-checkout set --no-cone --stdin
git checkout --quiet
echo "$path: $(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD), $(du -sh . | cut -f1 | tr -d ' ')"

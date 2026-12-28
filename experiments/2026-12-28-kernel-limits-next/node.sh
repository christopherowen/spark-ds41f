#!/usr/bin/env bash
# Everything of this work that needs a GPU and no engine, on one node, in at most 58 minutes: the unit tests of exp/2026-12-28-kernel-limits-on-gains,
# then this record's tests and timings. Runs only while the node's hold names kernel-limits and no container runs; does not write the hold.
#   mkdir -p ~/kernel-limits-next && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-28-kernel-limits-next \
#     && git show FETCH_HEAD:experiments/2026-12-28-kernel-limits-next/node.sh > ~/kernel-limits-next/node.sh \
#     && setsid -f bash ~/kernel-limits-next/node.sh > ~/kernel-limits-next/node.txt 2>&1 < /dev/null
set -uo pipefail
export UNTIL=$(( $(date +%s) + 58 * 60 ))
main=~/projects/spark-ds41f
[[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *kernel-limits* ]] || { echo "the hold of this node does not name this work"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
checkout() {  # checkout FOLDER BRANCH
    mkdir -p "$1"; git -C $main fetch -q origin "$2" || return 1
    [[ -d $1/repo ]] || git clone -q --shared --no-checkout $main "$1/repo" || return 1
    git -C "$1/repo" checkout -q --detach "$(git -C $main rev-parse FETCH_HEAD)" && echo "$(date -u +%T) $1/repo at $(git -C "$1/repo" log --oneline -1)"
}
checkout ~/kernel-limits-engine exp/2026-12-28-kernel-limits-on-gains || exit 1
checkout ~/kernel-limits-next exp/2026-12-28-kernel-limits-next || exit 1
timeout 1500 bash ~/kernel-limits-engine/repo/experiments/2026-12-28-kernel-limits-engine/node.sh tests; echo "$(date -u +%T) tests of the merge ended with $?"
until [[ -z $(docker ps -q --filter label=kernel-limits-engine=test) ]]; do sleep 1; done
AB_BLOCKS=4 ~/kernel-limits-next/repo/experiments/2026-12-28-kernel-limits-next/run.sh all; echo "$(date -u +%T) timings ended with $?"

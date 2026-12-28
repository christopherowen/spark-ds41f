#!/usr/bin/env bash
# On each node: setup.sh COMMIT HEAD PEER [FIX...]   This branch's checkout at COMMIT, a node map with the ring neighbours
# HEAD (rank 0) and PEER (rank 1), and the packages the profiles mount:
#   pkg/plan: COMMIT without the change of the last chunk, for off.json and on.json      pkg/last: with it
# FIX: commits of other branches whose changes to spark_ds41 go into both.
set -euo pipefail
commit=$1 head=$2 peer=$3; shift 3
last_chunk=42804f6b4a7
R=~/spark-lab/agents/two-spark-prompt-plan; mkdir -p $R/pkg; cd $R
[[ -d repo ]] || git clone -q --filter=blob:none --no-checkout https://github.com/christopherowen/spark-ds41f.git repo
cd repo; git fetch -q origin; git checkout -q --detach "$commit"; git log --oneline -1 | cat
python3 experiments/2026-12-28-two-spark-prompt-plan/node_map.py ~/projects/spark-ds41f/config/nodes-ring4.local.json "$head" "$peer" config/nodes-two-spark-prompt-plan.local.json
src=packages/spark_ds41/spark_ds41
for arm in plan last; do
    rm -rf ../pkg/$arm ../pkg/tmp; mkdir ../pkg/tmp
    git archive "$commit" $src | tar x -C ../pkg/tmp
    [[ $arm == plan ]] && git diff $last_chunk $last_chunk^ -- $src | patch -sp1 -d ../pkg/tmp
    for fix in "$@"; do git diff "$fix^" "$fix" -- $src | patch -sp1 -d ../pkg/tmp; done
    find ../pkg/tmp -name '*.orig' -delete
    mv ../pkg/tmp/$src ../pkg/$arm; rm -r ../pkg/tmp
    echo "$arm $(cd ../pkg/$arm && find . -type f | sort | xargs sha256sum | sha256sum | cut -c1-12)"
done

#!/usr/bin/env bash
# On each node: setup.sh COMMIT [FIX...]   This branch's checkout at COMMIT, the node map of the site's two direct
# neighbours (config/nodes-direct2.local.json: dgx1 is rank 0, dgx2 rank 1), and the packages the profiles mount:
#   pkg/plan: COMMIT without the change of the last chunk, for off.json and on.json      pkg/last: with it
#   pkg/r12: candidate-91 r12 as it is, only to show that the test of the missing wait fails there
# FIX: commits of other branches whose changes to spark_ds41 go into both.
set -euo pipefail
commit=$1; shift
last_chunk=42804f6b4a7
R=~/spark-lab/agents/two-spark-prompt-plan; mkdir -p $R/pkg; cd $R
[[ -d repo ]] || git clone -q --filter=blob:none --no-checkout https://github.com/christopherowen/spark-ds41f.git repo
cd repo; git fetch -q origin; git checkout -q --detach "$commit"; git log --oneline -1 | cat
python3 experiments/2026-12-28-two-spark-prompt-plan/node_map.py ~/projects/spark-ds41f/config/nodes-direct2.local.json config/nodes-two-spark-prompt-plan.local.json
src=packages/spark_ds41/spark_ds41
rm -rf ../pkg/r12 ../pkg/tmp; mkdir ../pkg/tmp; git archive df4128d1feb $src | tar x -C ../pkg/tmp; mv ../pkg/tmp/$src ../pkg/r12; rm -r ../pkg/tmp
for arm in plan last; do
    rm -rf ../pkg/$arm ../pkg/tmp; mkdir ../pkg/tmp
    git archive "$commit" $src | tar x -C ../pkg/tmp
    [[ $arm == plan ]] && git diff $last_chunk $last_chunk^ -- $src | patch -sp1 -d ../pkg/tmp
    for fix in "$@"; do git diff "$fix^" "$fix" -- $src | patch -sp1 -d ../pkg/tmp; done
    find ../pkg/tmp -name '*.orig' -delete
    mv ../pkg/tmp/$src ../pkg/$arm; rm -r ../pkg/tmp
    echo "$arm $(cd ../pkg/$arm && find . -type f | sort | xargs sha256sum | sha256sum | cut -c1-12)"
done

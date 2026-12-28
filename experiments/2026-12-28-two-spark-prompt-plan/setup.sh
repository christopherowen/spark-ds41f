#!/usr/bin/env bash
# On each node: setup.sh COMMIT HEAD PEER [FIX...]   This branch's checkout at COMMIT, the node map with HEAD as rank 0
# and PEER as rank 1 (names in nodes-switched8), and the packages the profiles mount:
#   pkg/plan: this branch without the change of the last chunk, for off.json and on.json      pkg/last: with it
# FIX: commits of other branches whose changes to spark_ds41 go into both.
set -euo pipefail
commit=$1 head=$2 peer=$3; shift 3
plan=85917b154ee
R=~/spark-lab/agents/two-spark-prompt-plan; mkdir -p $R/pkg; cd $R
[[ -d repo ]] || git clone -q --filter=blob:none --no-checkout https://github.com/christopherowen/spark-ds41f.git repo
cd repo; git fetch -q origin; git checkout -q --detach "$commit"; git log --oneline -1 | cat
python3 - "$head" "$peer" <<'P'
import json, os, sys
nodes = json.load(open(os.path.expanduser("~/projects/spark-ds41f/config/nodes-switched8.local.json")))
pick = [next(n for n in nodes["nodes"] if n["name"] == name) for name in sys.argv[1:]]
for rank, node in enumerate(pick):
    node.update(rank=rank, head=rank == 0)
    node.pop("roce_gid_index", None)
nodes["nodes"] = pick
json.dump(nodes, open("config/nodes-two-spark-prompt-plan.local.json", "w"), indent=1)
print(nodes["ssh_user"], [(n["name"], n["management_ip"]) for n in pick])
P
path=packages/spark_ds41/spark_ds41
for arm in plan last; do
    from=$plan; [[ $arm == last ]] && from=$commit
    rm -rf ../pkg/$arm ../pkg/tmp; mkdir ../pkg/tmp
    git archive "$from" $path | tar x -C ../pkg/tmp
    for fix in "$@"; do git diff "$fix^" "$fix" -- $path | patch -sp1 -d ../pkg/tmp; done
    mv ../pkg/tmp/$path ../pkg/$arm; rm -r ../pkg/tmp
    echo "$arm $(cd ../pkg/$arm && find . -type f | sort | xargs sha256sum | sha256sum | cut -c1-12)"
done

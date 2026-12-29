#!/usr/bin/env bash
# setup.sh COMMIT, on dgx1: a checkout of its own at COMMIT on dgx1 and dgx2, a branch that also has ../2026-12-29-two-spark-window and candidate-91 r19's lock.
# Starts nothing. Needs the image of experiments/2026-12-27-candidate-91/tp2-direct.json on both nodes.
set -uo pipefail
commit=$1 own=~/projects/two-spark-slots peer=swank@dgx2-internal
far() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$peer" "$@"; }
stop() { echo "STOP: $*"; exit 1; }
[[ $(hostname) == dgx1 && $(far hostname) == dgx2 ]] || stop "this is not dgx1 with dgx2 beside it"
checkout="set -e; [ -d $own ] || git clone -q --filter=blob:none --no-checkout https://github.com/christopherowen/spark-ds41f.git $own; cd $own; git fetch -q origin
git checkout -q --detach $commit; mkdir -p cache/two-spark-kv cache/two-spark-engine; cp ~/projects/spark-ds41f/config/nodes-direct2.local.json config/nodes-two-spark-slots.local.json; git status --porcelain; git rev-parse HEAD"
[[ $(bash -c "$checkout") == "$commit" && $(far "$checkout") == "$commit" ]] || stop "a checkout is not clean at $commit"
cd $own; cmp config/nodes-two-spark-slots.local.json <(far cat $own/config/nodes-two-spark-slots.local.json) || stop "the nodes have different node maps"
image=$(python3 -c 'import json; print(json.load(open("experiments/2026-12-27-candidate-91/tp2-direct.json"))["set"]["container"]["image"])')
content="docker image inspect $image --format '{{json .RootFS}}{{json .Config}}' 2>/dev/null | sha256sum"
bash -c "docker image inspect $image > /dev/null" && [[ $(bash -c "$content") == $(far "$content") ]] || stop "$image is not the same on both nodes"
# The experts of 40 layers on both nodes and the Engram rows of two Sparks, so that no start writes them; and room for 16 GB of saved conversations.
files='cd ~/projects/spark-ds41f/cache/ds41_expert_slots/8108c1f477ea07125394e8be834696f6f9b13cfe/tp2-rankN && find . -name "layer_*.bin" -size +3000M | wc -l; ls ~/projects/spark-ds41f/cache/spark-ds41f/engram-264-v1/*-tp2-rankN-*.packed | wc -l'
[[ $(bash -c "${files//rankN/rank0}" | tr '\n' ' ') == "40 2 " && $(far "${files//rankN/rank1}" | tr '\n' ' ') == "40 2 " ]] || stop "expert or Engram files of two Sparks are missing"
room='test $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) -gt 60'
bash -c "$room" && far "$room" || stop "less than 60 GiB of a disk are free"
echo "ready: $own at $commit on both nodes, $image"

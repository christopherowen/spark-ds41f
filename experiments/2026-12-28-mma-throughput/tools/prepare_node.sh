#!/usr/bin/env bash
# Set up ~/mma-throughput on a fresh node, from a checkout of this branch there: prepare_node.sh BASE
# BASE: the commit without the directive that the branch's package is compared with (the candidate last merged into the branch).
# Copies and unpacks a few files, compiles nothing. Only with the node's hold in my name.
set -euo pipefail
base=$(git rev-parse --verify "$1^{commit}"); cd "$(git rev-parse --show-toplevel)"
runs=experiments/2026-12-28-mma-throughput/runs home=$HOME/mma-throughput
jq -e '.holder | contains("mma-throughput")' ~/spark-hold.json > /dev/null || { echo "the hold is not mine"; exit 1; }
image=$(jq -r .set.container.image experiments/2026-12-27-candidate-91/tp1.json); docker image inspect "$image" > /dev/null
free=$(df --output=avail -B1G "$HOME" | tail -1); (( free > 60 )) || { echo "only $free GB free: the caches and a 16 GB KV file need about 30"; exit 1; }
mkdir -p "$home"/{out,tilelang,tilelang-off,tilelang-all,base} cache/mma-kv; rm -rf "$home/base/packages"
git archive "$base" packages/spark_ds41/spark_ds41 | tar -x -C "$home/base"; echo "$base" > "$home/base/commit"
gunzip -c $runs/code-check.json.gz > "$home/check.json"
for n in 1 4; do gunzip -c $runs/served-tp$n.json.gz > "$home/served-tp$n.json"; done
mkdir -p "$home/old-kernels"; tar -xzf $runs/changed-kernel-sources.tar.gz -C "$home/old-kernels"
tar -xzf $runs/node-logs.tar.gz -C "$home" ./candidates.txt
echo "image $image, base $(git log -1 --format=%h "$base"), branch $(git log -1 --format=%h), $free GB free"
diff -rq "$home/base/packages/spark_ds41/spark_ds41" packages/spark_ds41/spark_ds41 || true  # what the branch changes: nothing but its kernels may show

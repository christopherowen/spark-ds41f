#!/usr/bin/env bash
# setup.sh COMMIT [BRANCH] [PROFILE], once on the node: a checkout of its own beside the main one, whose config/site.json is for the cluster, and a map of this node alone.
set -euo pipefail
main=~/projects/spark-ds41f repo=~/draft-price/repo branch=${2:-exp/2026-12-28-draft-price} profile=${3:-experiments/2026-12-28-draft-price/tp1.json}
git -C "$main" fetch -q origin "$branch"
[[ -d $repo ]] || { mkdir -p ~/draft-price; git clone -q --shared --no-checkout "$main" "$repo"; }
git -C "$repo" checkout -q --detach "$1"
printf '{\n  "schema_version": 1,\n  "ssh_user": "%s",\n  "nodes": [\n    {"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}\n  ]\n}\n' "$USER" "$(hostname)" > "$repo/config/nodes-tp1.local.json"
cd "$repo"; git log -1 --format='%h %s'; bin/spark --cluster-config "$profile" cluster start --unqualified-shape --change-shape 2>&1 | tail -15

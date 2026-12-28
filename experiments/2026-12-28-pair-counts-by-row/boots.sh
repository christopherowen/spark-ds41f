#!/usr/bin/env bash
# boots.sh OUTDIR GROUPS NAME:COMMIT:DRAFTS...   Boots back to back on this node while the hold is ours.
out=$1 groups=$2; shift 2
cd "$(git rev-parse --show-toplevel)"
for a in "$@"; do
  grep -q '"token": "long-copies-' ~/spark-hold.json || { echo "the hold is not ours, stopping"; exit 3; }
  IFS=: read -r name commit drafts <<< "$a"
  echo "== $name $(date -u +%T)"
  experiments/2026-12-28-pair-counts-by-row/arm.sh "$name" "$commit" "$drafts" "$groups" "$out"
done
echo "== finished $(date -u +%T)"

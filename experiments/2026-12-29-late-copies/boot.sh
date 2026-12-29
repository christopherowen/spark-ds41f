#!/usr/bin/env bash
# One boot on a dgx node with a record of every piece, about 7 minutes: boot.sh NAME
# In a checkout that node.sh of 2026-12-28-prompt-gaps has prepared (~/prompt-gaps/repo). The caller's hold covers the node.
set -uo pipefail
name=${1:?}; cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-29-late-copies out=$PWD/../late-copies
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
sudo -n rm -rf cache/kv/pieces && mkdir -p cache/kv/pieces "$out"
export SONAR=${SONAR:-$(ls -d ~/projects/spark-ds41f/.work/sonar/"$(jq -r .revision config/sonar.json)")}
PIECES=$PWD/cache/kv/pieces PATCH=$PWD/$here/pieces.patch experiments/2026-12-28-prompt-gaps/arm.sh "$name" HEAD nowarm,pieces "$out"
ls -la cache/kv/pieces
python3 $here/pieces.py $(ls cache/kv/pieces/*.bin | sort -V) > "$out/$name/pieces.txt"
grep "\[pieces\]" "$out/$name/engine.log" | cut -c1-200 >> "$out/$name/pieces.txt"
mv cache/kv/pieces/*.bin "$out/$name/" 2>/dev/null || sudo -n mv cache/kv/pieces/*.bin "$out/$name/" # stay on the node, about 40 MB each
sudo -n rm -rf cache/kv/pieces
echo "$(date -u +%T) boot $name done"

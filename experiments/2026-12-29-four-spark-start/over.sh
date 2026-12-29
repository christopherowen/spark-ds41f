#!/usr/bin/env bash
# Writes a tar archive to standard output with what ring.json mounts besides spark_ds41: sparknet/ and roce/ from image r15-locked, tokenizers/ from image r12 with vLLM patch 0061.
# Usage, on a node that has both images: over.sh PATCH > over.tar        PATCH: vllm-shared-vocabulary/0061-….patch of the commit
set -euo pipefail
patch=$(realpath "$1"); work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
take() { docker run --rm --network none --entrypoint tar "spark-ds41f:exp-candidate-91-$1" -C "$2" -c "${@:3}"; }
take r15-locked /usr/local/lib/python3.14/dist-packages --exclude=__pycache__ sparknet | tar -x -C "$work"
take r15-locked /opt/sparknet roce | tar -x -C "$work"
mkdir "$work/vllm-tree"; take r12 /opt/spark-ds41f/candidate/vllm vllm/tokenizers tests/tokenizers_ | tar -x -C "$work/vllm-tree"
patch -s -p1 -d "$work/vllm-tree" < "$patch"
mkdir "$work/tokenizers"; cp "$work/vllm-tree/vllm/tokenizers/"{hf,deepseek_v41}.py "$work/tokenizers/"
(cd "$work" && find sparknet -name "*.pyc" -prune -o -type f -print >&2 | wc -l; ls roce >&2)
tar -c -C "$work" sparknet roce tokenizers

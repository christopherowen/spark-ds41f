#!/bin/bash
# prepare.sh IMAGE DIR: the three vLLM files redo/vllm.patch changes, from the image, patched into DIR
set -e
here=$(cd "$(dirname "$0")" && pwd); tmp=$(mktemp -d)
for f in v1/core/sched/scheduler.py v1/request.py v1/worker/gpu/model_runner.py; do
  mkdir -p "$tmp/vllm/$(dirname $f)" "$2/$(dirname $f)"
  docker run --rm --network none --entrypoint cat "$1" /opt/spark-ds41f/candidate/vllm/vllm/$f > "$tmp/vllm/$f"
done
(cd "$tmp" && patch -p1 --fuzz=0 < "$here/vllm.patch")
cp -r "$tmp/vllm/." "$2/"; rm -r "$tmp"

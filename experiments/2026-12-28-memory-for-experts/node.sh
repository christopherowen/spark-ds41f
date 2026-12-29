#!/usr/bin/env bash
# The whole measurement with 64 KiB pages on one node: node.sh COMMIT      about 95 minutes
#   checkout in ~/memory-for-experts/repo, unit tests, two kernel timings (7 min); base-1; one short boot that sizes the slots; slots-1, base-2, slots-2
# Run a copy of this file: ssh NODE 'bash -s COMMIT' < node.sh, best under nohup. Needs the image of candidate-91 r10, the packed Engram files for one
# Spark and 60 GiB of free disk. Runs only while the holder in ~/spark-hold.json names "memory"; it writes neither the hold nor its heartbeat. Stops at the
# first test or boot that fails, before a boot that finds less than 40 GiB of free disk, and never touches an engine it did not start.
# A boot that ended well is not repeated, so the same command goes on after a stop. Results: ~/memory-for-experts/out. At the end it deletes its caches.
set -uo pipefail
commit=${1:?COMMIT of exp/2026-12-28-memory-for-experts} main=~/projects/spark-ds41f repo=~/memory-for-experts/repo out=~/memory-for-experts/out
here=experiments/2026-12-28-memory-for-experts
export IMAGE=spark-ds41f:exp-candidate-91-r10
mkdir -p "$out"
say() { echo "$(date -u +%T) $*" | tee -a "$out/node.log"; }
stop() { say "stopped: $*"; exit 1; }
free_disk() { df --output=avail -BG ~ | tail -1 | tr -dc 0-9; }
ready() {
    [[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *memory* ]] || stop "the hold of this node does not name this work"
    [[ -z $(docker ps -q) ]] || stop "a container runs on this node"
    (( $(free_disk) >= $1 )) || stop "$(free_disk) GiB of free disk, $1 needed"
}
ready 60
docker image inspect "$IMAGE" > /dev/null 2>&1 || stop "no image $IMAGE"
for layer in 1 14; do ls $main/cache/spark-ds41f/engram-*/engram-layer$layer-tp1-rank0-*.packed > /dev/null 2>&1 || stop "no packed Engram file of layer $layer for one Spark"; done
git -C $main fetch -q origin exp/2026-12-28-memory-for-experts || stop "fetch"
[[ -d $repo ]] || git clone -q --shared --no-checkout $main $repo || stop "clone"
git -C $repo checkout -q --detach "$commit" || stop "checkout of $commit"
cd $repo || exit 1
printf '{\n  "schema_version": 1,\n  "ssh_user": "%s",\n  "nodes": [\n    {"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}\n  ]\n}\n' "$USER" "$(hostname)" > config/nodes-tp1.local.json
say "$(git log -1 --format='%h %s')"

if ! grep -qx "exit 0" "$out/unit.txt" 2> /dev/null; then
    $here/unit.sh "$out/unit.txt" tests/test_prompt_memory.py tests/v1/worker/test_worker_and_cudagraph_seams.py tests/v1/worker/test_program_copies.py \
        tests/v1/worker/test_display_carveout.py tests/model_executor/model_loader/test_position_table.py tests/model_executor/model_loader/test_mapped_table.py \
        tests/model_executor/model_loader/test_direct_loader_cuda.py tests/kernels/test_deepseek_v41_tilelang_embedding.py \
        tests/kernels/test_deepseek_v41_engram_rows.py tests/models/test_deepseek_v4_1_engram.py tests/kernels/moe/test_expert_pool_prefill_plan.py > /dev/null
    say "unit tests: $(grep -E ' (passed|failed)' "$out/unit.txt" | tail -1)"
    grep -qx "exit 0" "$out/unit.txt" || stop "unit tests failed, see unit.txt"
fi
snapshot=$(cd ~/.cache/huggingface/hub && ls -d models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/* | head -1)
SCRIPT=1 $here/unit.sh "$out/mapped-table.txt" here/mapped_table.py "/hub/$snapshot" > /dev/null; say "token rows from the file: $(tail -1 "$out/mapped-table.txt")"
SCRIPT=1 $here/unit.sh "$out/gather-rows.txt" here/gather_rows.py > /dev/null; say "Engram rows from ordinary memory: $(tail -1 "$out/gather-rows.txt")"

boot() {
    grep -qx ok "$out/$1/client.txt" 2> /dev/null && return
    ready 40
    $here/arm.sh "$1" "$2" "$3" "$out" > "$out/$1.txt" 2>&1
    say "$1: $(grep -hE '^start exit|lowest MemAvailable while' "$out/$1/summary.txt" 2> /dev/null | tr '\n' ' ')"
    grep -qx ok "$out/$1/client.txt" 2> /dev/null || stop "boot $1 failed, see $1.txt and $1/"
}
all=straight,lite,four,mid,long,longer
boot base-1 base-64k $all
boot sizing change-64k mid,longer
say "$(python3 $here/size_slots.py "$out" 2>&1 | tail -1)"
[[ -s $here/slots-64k.local.json ]] || stop "no profile with more slots"
boot slots-1 slots-64k.local $all
boot base-2 base-64k $all
boot slots-2 slots-64k.local $all
cp $here/slots-64k.local.json "$out/"
python3 $here/compare.py "$out" | tee "$out/compare.txt"
docker rm spark-ds41f > /dev/null
sudo -n rm -rf cache/memory cache/memory-jit cache/memory-kv
say "done"

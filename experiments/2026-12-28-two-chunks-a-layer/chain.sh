#!/usr/bin/env bash
# The prompt changes of one Spark on one dgx node, each compared with the one before: chain.sh [ARM...], about 2 h 20 min for all.
# The node's hold must name two-chunks-a-layer; whoever wrote it keeps its heartbeat. Works in ~/prompt-gaps with a checkout and a container of its own.
# What has finished is not run again. ~/prompt-gaps/stop stops before the next arm, and nothing starts after LAST (UTC). The hold stays. Start:
#   mkdir -p ~/prompt-gaps && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-prompt-changes-on-r15 \
#     && git show FETCH_HEAD:experiments/2026-12-28-two-chunks-a-layer/chain.sh > ~/prompt-gaps/chain.sh \
#     && setsid -f bash ~/prompt-gaps/chain.sh > ~/prompt-gaps/chain.txt 2>&1 < /dev/null
#
#   even    a long prompt's missing experts spread over the layers: exp/2026-12-28-even-misses-r13
#   ahead   and the next layer's experts read during attention: exp/2026-12-29-read-ahead-in-attention
#   both    and less time between a layer's routes and its kernels: exp/2026-12-29-prompt-gaps-with-read-ahead
#   chunks  and chunks of 61,440 tokens while a prompt is alone: exp/2026-12-29-two-chunks-on-read-ahead
# All four on candidate-91 r15 with the fix of its moves between slots (16c1ccecd16), merged one after the other on this branch, which is for tests only.
set -uo pipefail
work=~/prompt-gaps main=~/projects/spark-ds41f out=~/prompt-gaps/runs here=experiments/2026-12-28-prompt-gaps last=${LAST:-2026-12-29 07:30}
arms=("$@"); (( $# )) || arms=(even-1 ahead-1 both-1 chunks-1 chunks-2 both-2 ahead-2 even-2)
mine() { [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *two-chunks-a-layer* ]]; }
mine || { echo "the hold does not name two-chunks-a-layer"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
mkdir -p $out
free_disk() { df --output=avail -BG ~ | tail -1 | tr -dc 0-9; }
(( $(free_disk) >= 60 )) || { echo "$(free_disk) GiB of free disk, 60 needed"; exit 1; }
docker image inspect spark-ds41f:exp-candidate-91-r12 > /dev/null 2>&1 || { echo "the image is not on this node"; exit 1; }
for layer in 1 14; do ls $main/cache/spark-ds41f/engram-*/engram-layer$layer-tp1-rank0-*.packed > /dev/null || { echo "no packed Engram file of layer $layer"; exit 1; }; done
[[ -d $work/repo/.git ]] || { git clone -q --shared --no-checkout $main $work/repo && git -C $work/repo remote set-url origin "$(git -C $main remote get-url origin)"; } || exit 1
cd $work/repo
git fetch -q origin "${BRANCH:-exp/2026-12-29-prompt-changes-on-r15}" && git checkout -q --detach FETCH_HEAD || exit 1
printf '{\n  "schema_version": 1,\n  "ssh_user": "%s",\n  "nodes": [\n    {"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}\n  ]\n}\n' "$USER" "$(hostname)" > config/nodes-tp1.local.json
jq '.set.expert_offload = {global_slots: 5640, prefill_memory_slots: 526}' $here/tp1.json > $here/tp1.local.json || exit 1
export SONAR=$(ls -d $main/.work/sonar/"$(jq -r .revision config/sonar.json)") || exit 1
declare -A version=([even]=51f3c9fb731 [ahead]=${AHEAD:-db387e8c681} [both]=${BOTH:-0c45ab17fdd} [chunks]=${CHUNKS_AT:-1c51bda03ac})
echo "$(date -u +%T) at $(git log --oneline -1)"
finished() { tail -n 1 "$out/$1" 2>/dev/null | grep -q "^exit 0"; }

finished doctor.txt || { bin/spark --cluster-config $here/tp1.local.json doctor > $out/doctor.txt 2>&1; echo "exit $?" >> $out/doctor.txt; tail -2 $out/doctor.txt; }
finished recipe.txt || { python3 -m unittest tests/test_recipe.py > $out/recipe.txt 2>&1; echo "exit $?" >> $out/recipe.txt; tail -3 $out/recipe.txt; }
tests=(tests/kernels/moe/test_expert_pool_moves.py tests/test_native_reader_failures.py tests/test_expert_guess.py tests/kernels/moe/test_expert_pool_fast_decode.py tests/kernels/moe/test_expert_pool_optimizations.py
    tests/kernels/moe/test_expert_pool_prefill_plan.py tests/v1/core/test_prefill_layer_segments.py tests/test_cluster_features.py tests/models/test_deepseek_v4_1_layer_segments.py)
[[ " ${arms[*]}" != *" ahead"* ]] || finished unit-ahead.txt || $here/unit.sh ahead "${version[ahead]}" $out/unit-ahead.txt "${tests[@]}"
[[ " ${arms[*]}" != *" both"* ]] || finished unit-both.txt || $here/unit.sh both "${version[both]}" $out/unit-both.txt "${tests[@]}"
if [[ " ${arms[*]}" == *" chunks"* ]]; then
    finished unit-chunks.txt || $here/unit.sh chunks "${version[chunks]}" $out/unit-chunks.txt "${tests[@]}" tests/v1/core/test_long_chunks.py
    # Three of these fail with 64 KiB pages in candidate-91 too, so they decide nothing here: the failures with and without the change are compared.
    for kind in both chunks; do [[ -s $out/unit-memory-$kind.txt ]] || $here/unit.sh $kind "${version[$kind]}" $out/unit-memory-$kind.txt tests/test_prompt_memory.py; done
fi
for arm in "${arms[@]}"; do
    kind=${arm%-*} groups=sizes,several,c1,c4 chunks=
    [[ $kind == chunks ]] && chunks=1
    [[ $kind == chunks || $kind == both ]] && groups+=,arrive
    grep -q "^done" $out/$arm/client.txt 2>/dev/null && continue
    [[ $kind == even ]] || finished unit-$kind.txt || { echo "$arm not booted: the tests of $kind failed"; continue; }
    [[ -e $work/stop ]] && { echo "stopped before $arm"; exit 3; }
    (( $(date +%s) < $(date -u -d "$last" +%s) )) || { echo "it is after $last, stopped before $arm"; exit 3; }
    mine || { echo "the hold names somebody else, stopped before $arm"; exit 3; }
    (( $(free_disk) >= 40 )) || { echo "$(free_disk) GiB of free disk, stopped before $arm"; exit 3; }
    echo "$(date -u +%T) $arm ${version[$kind]:0:11}"
    CHUNKS=$chunks $here/arm.sh "$arm" "${version[$kind]}" $groups $out > $out/$arm.log 2>&1 || { echo "$arm failed: $(tail -3 $out/$arm/start.txt | cut -c1-300)"; continue; }
    tail -1 $out/$arm.log
done
echo "$(date -u +%T) all done"

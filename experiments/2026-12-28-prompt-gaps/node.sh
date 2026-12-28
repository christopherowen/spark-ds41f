#!/usr/bin/env bash
# All of it on one dgx node, about 1 h 50 min: node.sh [ARM...]   Without arguments: the tests, two boots of each version, three with marks.
# The node's hold must name two-chunks-a-layer; whoever wrote it keeps its heartbeat. Works in ~/prompt-gaps, with a checkout and a container of its own.
# What has finished is not run again. ~/prompt-gaps/stop stops before the next arm. Results: ~/prompt-gaps/runs. The hold stays at the end. Start:
#   mkdir -p ~/prompt-gaps && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-28-prompt-gaps \
#     && git show FETCH_HEAD:experiments/2026-12-28-prompt-gaps/node.sh > ~/prompt-gaps/node.sh \
#     && setsid -f bash ~/prompt-gaps/node.sh > ~/prompt-gaps/node.txt 2>&1 < /dev/null
#
# SLOTS="5898 563": the expert slots, and how many of them have memory between long prompts only. All versions run with the same.
#
#   base   everything of 2026-12-28 for one Spark: exp/2026-12-28-one-spark-gains, 2c5b6873489
#   even   and a long prompt's missing experts spread over the layers: exp/2026-12-28-even-misses
#   gaps   and less time between a layer's routes and its kernels: exp/2026-12-28-prompt-gaps
#   flat   base without the 96-row prompt kernels, only with marks
set -uo pipefail
work=~/prompt-gaps main=~/projects/spark-ds41f out=~/prompt-gaps/runs here=experiments/2026-12-28-prompt-gaps
arms=("$@"); (( $# )) || arms=(base-1 even-1 gaps-1 gaps-2 even-2 base-2 marks-flat marks-base marks-gaps)
mine() { [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *two-chunks-a-layer* ]]; }
mine || { echo "the hold does not name two-chunks-a-layer"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
mkdir -p $out
free_disk() { df --output=avail -BG ~ | tail -1 | tr -dc 0-9; }
(( $(free_disk) >= 60 )) || { echo "$(free_disk) GiB of free disk, 60 needed"; exit 1; }
for layer in 1 14; do ls $main/cache/spark-ds41f/engram-*/engram-layer$layer-tp1-rank0-*.packed > /dev/null || { echo "no packed Engram file of layer $layer"; exit 1; }; done
[[ -d $work/repo/.git ]] || { git clone -q --shared --no-checkout $main $work/repo && git -C $work/repo remote set-url origin "$(git -C $main remote get-url origin)"; } || exit 1
cd $work/repo
git fetch -q origin exp/2026-12-28-prompt-gaps && git checkout -q --detach FETCH_HEAD || exit 1
printf '{\n  "schema_version": 1,\n  "ssh_user": "%s",\n  "nodes": [\n    {"name": "%s", "rank": 0, "management_ip": "127.0.0.1", "head": true}\n  ]\n}\n' "$USER" "$(hostname)" > config/nodes-tp1.local.json
read -r slots between <<< "${SLOTS:-5640 526}"
jq --argjson slots "$slots" --argjson between "$between" '.set.expert_offload = {global_slots: $slots, prefill_memory_slots: $between}' $here/tp1.json > $here/tp1.local.json || exit 1
export SONAR=$(ls -d $main/.work/sonar/"$(jq -r .revision config/sonar.json)") || exit 1
declare -A version=([base]=2c5b6873489 [even]=beee0ef7bce [gaps]=$(git rev-parse HEAD) [flat]=2c5b6873489)
echo "$(date -u +%T) at $(git log --oneline -1), Sonar $SONAR"
finished() { tail -n 1 "$out/$1" 2>/dev/null | grep -q "^exit 0"; }

finished doctor.txt || { bin/spark --cluster-config $here/tp1.local.json doctor > $out/doctor.txt 2>&1; echo "exit $?" >> $out/doctor.txt; tail -2 $out/doctor.txt; }
finished recipe.txt || { python3 -m unittest tests/test_recipe.py > $out/recipe.txt 2>&1; echo "exit $?" >> $out/recipe.txt; tail -3 $out/recipe.txt; }
finished unit-gaps.txt || $here/unit.sh gaps "${version[gaps]}" $out/unit-gaps.txt
finished unit-even.txt || $here/unit.sh even "${version[even]}" $out/unit-even.txt tests/kernels/moe/test_expert_pool_prefill_plan.py tests/kernels/moe/test_expert_pool_optimizations.py
finished host-routes.txt || SCRIPT=/e/host_routes.py $here/unit.sh gaps "${version[gaps]}" $out/host-routes.txt 2048 8192 32768
for arm in "${arms[@]}"; do
    kind=${arm%-*} groups=sizes,several,c1,c4 marks= flat=
    [[ $arm == marks-* ]] && kind=${arm#marks-} groups=nowarm,marks marks=1
    [[ $arm == marks-flat ]] && flat=1
    grep -q "^done" $out/$arm/client.txt 2>/dev/null && continue
    if [[ $kind == even || $kind == gaps ]] && ! finished unit-$kind.txt; then echo "$arm not booted: the tests of $kind failed"; continue; fi
    [[ -e $work/stop ]] && { echo "stopped before $arm"; exit 3; }
    mine || { echo "the hold names somebody else, stopped before $arm"; exit 3; }
    (( $(free_disk) >= 40 )) || { echo "$(free_disk) GiB of free disk, stopped before $arm"; exit 3; }
    echo "$(date -u +%T) $arm ${version[$kind]:0:11}"
    MARKS=$marks FLAT=$flat $here/arm.sh "$arm" "${version[$kind]}" $groups $out > $out/$arm.log 2>&1 ||
        { echo "$arm failed, stopped: $(tail -3 $out/$arm/start.txt | cut -c1-300)"; exit 1; }
    tail -1 $out/$arm.log
done
echo "$(date -u +%T) all done"

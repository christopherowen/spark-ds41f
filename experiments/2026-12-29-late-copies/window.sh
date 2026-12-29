#!/usr/bin/env bash
# One window of about 45 minutes on a dgx node: the record of the late copies, a boot with 2026-12-29-read-ahead-in-attention, then four code requests repeated with even misses and with prompt gaps.
# window.sh [ARM...]   ARM: pieces-N, ahead-unit, pages (staging in huge pages, without an engine), ahead-N, ahead-code-N, even-code-N, gaps-code-N; both-unit, both-N, both-code-N are the read-ahead merged with prompt gaps. A boot with the read-ahead needs its unit tests passed. Needs a hold that names two-chunks-a-layer, and ~/prompt-gaps as node.sh of 2026-12-28-prompt-gaps leaves it.
#   cd ~/prompt-gaps/repo && git fetch -q origin exp/2026-12-29-late-copies && git checkout -q --detach FETCH_HEAD \
#     && setsid -f bash experiments/2026-12-29-late-copies/window.sh > ~/prompt-gaps/window.txt 2>&1 < /dev/null
set -uo pipefail
cd ~/prompt-gaps/repo || exit 1
here=experiments/2026-12-28-prompt-gaps out=~/prompt-gaps/runs
arms=("$@"); (( $# )) || arms=(${ARMS:-pieces-1 ahead-unit pages ahead-1 even-code-1 gaps-code-1})
[[ -f $here/tp1.local.json && -f config/nodes-tp1.local.json ]] || { echo "node.sh has not prepared this checkout"; exit 1; }
export SONAR=$(ls -d ~/projects/spark-ds41f/.work/sonar/"$(jq -r .revision config/sonar.json)") || exit 1
echo "$(date -u +%T) at $(git log --oneline -1)"
ahead=${AHEAD:-62e0600e4c9}
both=cc6e192e166448dd52e5157584d9519d304b8bb1
git fetch -q origin exp/2026-12-29-read-ahead-in-attention
git cat-file -e "$both^{commit}" 2>/dev/null || git fetch -q origin exp/2026-12-29-prompt-gaps-with-read-ahead
for arm in "${arms[@]}"; do
    [[ -e ~/prompt-gaps/stop ]] && { echo "stopped before $arm"; exit 3; }
    [[ $(jq -r .holder ~/spark-hold.json 2>/dev/null) == *two-chunks-a-layer* ]] || { echo "the hold does not name two-chunks-a-layer, stopped before $arm"; exit 3; }
    [[ -z $(docker ps -q) ]] || { echo "a container runs on this node, stopped before $arm"; exit 3; }
    (( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) >= 40 )) || { echo "less than 40 GiB of free disk, stopped before $arm"; exit 3; }
    grep -q "^done" $out/$arm/client.txt ~/prompt-gaps/late-copies/$arm/client.txt 2>/dev/null && continue
    echo "$(date -u +%T) $arm"
    case $arm in
        pieces-*) experiments/2026-12-29-late-copies/boot.sh "$arm" > ~/prompt-gaps/$arm.log 2>&1 ;;
        ahead-unit) # the test of the reader's fix has to fail with the reader from before
            READER=1ffdec0efaa $here/unit.sh ahead-old-reader "$ahead" $out/unit-ahead-old-reader.txt tests/test_native_reader_failures.py -k any_number \
                && echo "the test of the reader passes without its fix"
            $here/unit.sh ahead "$ahead" $out/unit-ahead.txt ;;
        probe) experiments/2026-12-29-late-copies/probe.sh $out/chain-queue.txt ;;
        ahead-retest) $here/unit.sh ahead "$ahead" $out/unit-ahead-2.txt tests/kernels/moe/test_expert_pool_prefill_plan.py ;;
        candidate-unit) git fetch -q origin exp/2026-12-29-prompt-gaps-for-candidate-91 && $here/unit.sh candidate FETCH_HEAD $out/unit-candidate.txt tests/kernels/moe/test_expert_pool_moves.py \
            tests/kernels/moe/test_expert_idle_reads.py tests/test_native_reader_failures.py tests/test_expert_guess.py tests/kernels/moe/test_expert_pool_fast_decode.py \
            tests/kernels/moe/test_expert_pool_optimizations.py tests/kernels/moe/test_expert_pool_prefill_plan.py tests/v1/core/test_prefill_layer_segments.py \
            tests/test_cluster_features.py tests/models/test_deepseek_v4_1_layer_segments.py ;;
        pages) experiments/2026-12-29-late-copies/huge-pages.sh $out/huge-pages.txt ;;
        both-unit) $here/unit.sh both "$both" $out/unit-both.txt ;;
        ahead-*|both-*) kind=${arm%%-*}
            grep -q "^exit 0" $(ls $out/unit-$kind*.txt | grep -v old-reader | tail -1) || { echo "no passed unit tests, $arm left out"; continue; }
            groups=sizes; [[ $arm == *-code-* ]] && groups=code4
            $here/arm.sh "$arm" "${!kind}" $groups $out > $out/$arm.log 2>&1 ;;
        even-*) $here/arm.sh "$arm" 45182f57d33 code4 $out > $out/$arm.log 2>&1 ;;
        gaps-*) $here/arm.sh "$arm" 9898f30a6fa code4 $out > $out/$arm.log 2>&1 ;;
    esac || echo "$arm failed"
done
echo "$(date -u +%T) all done"

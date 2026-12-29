#!/usr/bin/env bash
# build.sh NAME COMMIT [tokenizer] [SLOTS PROMPT_SLOTS KV_BYTES]   Sets up a build on this node: COMMIT's packages/spark_ds41 mounted over the image IMAGE, with COMMIT's own one-Spark profile.
# Only right where the image and COMMIT's lock differ in nothing but spark_ds41: the script compares the other trees and stops otherwise.
# "tokenizer" also mounts the two vLLM tokenizer files that the last patch, 0061 (one vocabulary for all copies), changes. Where COMMIT's own lock already has that patch, set
# IMAGE_LOCK to the path in COMMIT of the lock that IMAGE was built from; the profile then names that lock and the image's labels. Without the three numbers slots and KV size are the profile's.
# The plan of the start is in logs/NAME-plan.txt; its "code:" line names what would run.
set -uo pipefail; source "$(dirname "$0")/common.sh"; hold_is_ours
name=${1:?name} commit=${2:?commit}; shift 2; tokenizer=false; [[ ${1:-} == tokenizer ]] && { tokenizer=true; shift; }
image_lock=${IMAGE_LOCK:-} main=${MAIN:-$HOME/projects/spark-ds41f} image=${IMAGE:-spark-ds41f:exp-candidate-91-r12} profile=${PROFILE:-experiments/2026-12-27-candidate-91/tp1.json} tools=experiments/2026-12-28-memory-for-experts
b=$W/builds/$name; mkdir -p $b/kv
docker image inspect $image > /dev/null 2>&1 || stop "no image $image"
[[ -d $b/repo ]] || git clone -q --shared --no-checkout $main $b/repo || stop clone
git -C $b/repo remote set-url origin "$(git -C $main remote get-url origin)"
git -C $b/repo cat-file -e "$commit^{commit}" 2> /dev/null || git -C $b/repo fetch -q origin || stop "no commit $commit"
git -C $b/repo checkout -q --detach "$commit" || stop checkout
cd $b/repo || exit 1
ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' "$USER" "$(hostname)" "${ip:?this node is not in config/nodes.json}" > config/nodes-tp1.local.json
labels=$(docker image inspect -f '{{json .Config.Labels}}' $image)
differ=$(jq -r --argjson have "$labels" '.set.container.expected_labels | to_entries[] | select(.key != "local.spark-ds41f.spark_ds41.tree" and $have[.key] != .value) | .key' "$profile")
if [[ $image_lock ]]; then
    [[ -e $image_lock ]] || stop "no $image_lock in $commit"; say "$name: $image differs from the lock of $commit in: $(xargs <<< "$differ")"
    [[ -z $(grep -v '\.vllm\.' <<< "$differ") && $tokenizer == true ]] || stop "more than vLLM's tokenizer files differs"
else [[ -z $differ ]] || stop "$image is not the image of $commit in: $(xargs <<< "$differ")"; fi
rm -rf $b/arm; mkdir -p $b/arm/vllm
git archive "$commit:packages/spark_ds41" spark_ds41 | tar -x -C $b/arm || stop unpacking
# An image whose package is this very one, file by file, runs as it is; any other gets the commit's package mounted over its own.
own=false; rm -rf $b/image-package; mkdir -p $b/image-package; docker run --rm --network none --entrypoint tar $image -C /usr/local/lib/python3.14/dist-packages -c spark_ds41 | tar -x -C $b/image-package || stop "the image's package"
differs=$(diff -rq --exclude=__pycache__ --exclude='*.so' $b/arm/spark_ds41 $b/image-package/spark_ds41 | wc -l); (( differs == 0 )) && ! $tokenizer && own=true
if $tokenizer; then
    docker run --rm --network none --entrypoint tar $image -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C $b/arm/vllm || stop "the image's tokenizers"
    change=$(ls $tools/vllm/0061-*.patch experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/0061-*.patch 2> /dev/null | head -1); [[ $change ]] || stop "no patch 0061 in $commit"
    patch -s -f -p1 -d $b/arm/vllm < "$change" || stop "$change does not apply"
fi
jq -n --arg b "$b" --arg main "$main" --arg image $image --arg profile "$profile" --arg tree "$(jq -r '."local.spark-ds41f.spark_ds41.tree"' <<< "$labels")" --argjson patched $tokenizer --argjson own $own --arg lock "$image_lock" --argjson have "$labels" --argjson want "$(jq .set.container.expected_labels "$profile")" \
    --argjson s "${1:-null}" --argjson p "${2:-null}" --argjson kv "${3:-null}" '
    {notes: "one build of the comparison with the candidate", extends: {config: $profile}, set: ({nodes_config: "config/nodes-tp1.local.json", deployment: {path: "\($b)/repo"}, kv_offload: {capacity_gb: 16},
      container: {name: "spark-ds41f-gap", image: $image, expected_labels: (if $lock != "" then ($want | with_entries(.value = $have[.key])) else {"local.spark-ds41f.spark_ds41.tree": $tree} end),
        mounts: ([["\($main)/cache", "/cache", "rw"], ["\($b)/kv", "/cache/ds41_kv_nvme", "rw"]]
          + if $own then [] else [["\($b)/arm/spark_ds41", "/usr/local/lib/python3.14/dist-packages/spark_ds41", "ro"]] end
          + if $patched then [["hf.py", "deepseek_v41.py"][] | ["\($b)/arm/vllm/vllm/tokenizers/\(.)", "/opt/spark-ds41f/candidate/vllm/vllm/tokenizers/\(.)", "ro"]] else [] end)}}
      + (if $s then {expert_offload: {global_slots: $s, prefill_memory_slots: $p}} else {} end) + (if $lock != "" then {upstreams_config: $lock} else {} end) + (if $kv then {sizing: {kv_cache_memory_bytes: $kv}} else {} end))}' > config/gap.local.json || stop profile
bin/spark --cluster-config config/gap.local.json cluster start --replace --change-shape --unqualified-shape > $LOGS/$name-plan.txt 2>&1
grep -q "^preflight: clean" $LOGS/$name-plan.txt || stop "the start of $name would be refused: $(grep -E 'ERROR|refuse' $LOGS/$name-plan.txt | head -3 | tr '\n' ' ')"
say "$name READY: $(git log -1 --format='%h %s'), slots ${1:-of the profile} (${2:-its own} for prompts), KV ${3:-of the profile}, tokenizer files $tokenizer, package $($own && echo "of the image" || echo "mounted, $differs files differ from the image's"); $(grep -m1 '^code:' $LOGS/$name-plan.txt || echo 'no code: line (older than the start check)')"

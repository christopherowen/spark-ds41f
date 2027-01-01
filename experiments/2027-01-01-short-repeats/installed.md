# Installed saved ends on candidate 92

The [capacity comparison](../2027-01-01-saved-end-capacity/README.md)
selected a fixed limit of 2,048. The [short repeats](README.md) separate
the effects of arrival order and scheduler work. Verify the combination
in the installed image with the newer two-hop gather. Use two independent
warm starts of the four-node ring on 64 KiB pages with Flash-1214.
This is a candidate screen. Other shapes and the full release suites
remain part of qualification before a freeze.

## Source and controls

The base is candidate 92 revision 9 at
`87c073f40e1df25ac08004965a82e49dd71c0faf`.
The [installed profile](installed.json) at
`37ae25b15f4d852a2e93a9f5b577db246926a849` inherits its image,
labels and lock from revision 10. Only the checkout, engine name and
two cache mounts differ from the ring recipe. Mount the existing packs
read-only and keep all writes under the experiment checkout.

The package tree `605252f7f9b8eb0b0a3d34d10c66c33d968abc1b` matches
the bounded search at `00a01aa197da11c28d21f221503d5620b58a3b67` including
tests. The limit covers prompt and answer ends together. A record can
outlive the pages it needs. Retaining a record does not ensure a hit.
Compare the same scored histories with both earlier 2,048 boots.
For changed questions compare with the corresponding fresh answers.
Compare true continuations that reached the donor answer with immediate
returns. Check freshly constructed misses separately.

Use the [recorded capacity runs](results/capacity.json) for the original
candidate, the repaired 256 control and the repaired 2,048 control. The
first two comparisons measure the combined effect of several changes.
The third checks that the installed build retains the benefit of the
larger table. All three include a change in SparkNet. Only the original
repaired capacity sweep isolates the change in size. No paired returning
chat runs at 256 with the new indexes were performed.

## Reproduction

Use a fresh detached checkout of the installed commit. Check the
candidate profiles, prepare the upstream series from the pinned revisions
and check the release catalogue. Inspect the dry build plan and require
the unique tag, commit, package digest and SparkNet tree before applying it.

```sh
export PYTHONDONTWRITEBYTECODE=1
p=experiments/2026-12-29-candidate-92
exp=experiments/2027-01-01-short-repeats
git diff --check 87c073f40e1df25ac08004965a82e49dd71c0faf HEAD
git diff --exit-code 00a01aa197da11c28d21f221503d5620b58a3b67 HEAD -- packages
bin/spark doctor
for f in "$p"/tp*.json "$p/smoke/tp1.json" "$exp/installed.json"; do
    bin/spark --cluster-config "$f" doctor
done
bin/spark --cluster-config "$p/tp4.json" build prepare
bin/spark --cluster-config "$p/tp4.json" build check | tee ../build-check.log
ctx=$(awk '/^build inputs OK: /{print $NF}' ../build-check.log)
python3 -B scripts/release_tests.py check "$ctx/src/vllm" 770a0d5eab903ce8c34f7fd24334cb190dabae94 HEAD
python3 -B -m unittest discover -s tests -p 'test_*.py'
bin/spark --cluster-config "$p/tp4.json" build image
bin/spark --cluster-config "$p/tp4.json" build image --apply
```

Keep the build log outside the checkout. Check the two hardware cases
from [revision 8](../2026-12-29-candidate-92/receipts/verification-r8.md)
in the image. Compare the installed `saved_ends.py` and `prompt_rows.py`
byte for byte with the image's build sources. Check both prebuilt readers
and run the focused set from the same image.

```bash
d=/opt/spark-ds41f/candidate
image=spark-ds41f:exp-candidate-92-r10
docker run --rm --pull=never --network=none --gpus all --entrypoint python3 \
    --memory=24g --memory-swap=24g -e OMP_NUM_THREADS=6 -e PYTHONDONTWRITEBYTECODE=1 \
    -e HF_HUB_OFFLINE=1 -w "$d/spark_ds41" -e PYTHONPATH="$d/spark_ds41:$d/vllm" "$image" \
    -B -m pytest -q -p no:cacheprovider --disable-warnings --tb=short -rfs \
    tests/v1/core/test_{saved_ends,ced_prefix_restore,ced_prefix_window,ends_on_drive,shared_window,kv_offload_poisoned_slots,kv_offload_replay_alignment}.py \
    tests/v1/worker/test_prompt_rows.py
```

Follow the [capacity commands](../2027-01-01-saved-end-capacity/README.md#measurements)
for both boots, setting `profile=experiments/2027-01-01-short-repeats/installed.json`.
Use a fresh capture directory for each. Check the four image IDs after
sync, verify live memory guards, and reject any mounted package source.
Keep the same pinned client, all three chat mixes, request order,
pressure distances, token budgets, scored controls and workload interval.
Run `reduce.py` from the retention experiment on each age capture.
Save the build receipt as `verified10/image-r10.json` in the capture root.
The [comparison](installed.py) checks that the controller deployed the
commit in that receipt. It uses the original capacity reduction and
the recorded references.

```sh
python3 -B "$exp/installed.py" "$root" installed10-1 installed10-2
```

Preserve every pairing of the boots and both repeat
spreads. A change clears the repeat check only when its smallest
advantage across all four pairings exceeds both spreads.

## Preparation

The Git bundle was verified on all four nodes. The first attempt
stopped before the first doctor check. The reservation check used a
relative filename after changing directory. Using the full path fixed
the controller. The next two attempts stopped in the offline checks.
The first lacked the switched node maps. The second used four entries
for the three-node triangle. All failures preceded the image build.

In the isolated build checkout, copy the supplied switched examples
for offline validation and use the site's three-node map as the
triangle default. The separate four-node map matched the site's ring
map byte for byte. Only this ring ran the model.

```sh
for f in config/examples/nodes-switched*.json; do
    cp "$f" "config/$(basename "$f" .json).local.json"
done
cp config/nodes-tp3.local.json config/nodes.json
```

The default doctor, 28 candidate profiles, single-node smoke profile
and installed ring profile all passed. The controller ran five offline
profile checks concurrently on the idle head. The vLLM, TileLang and
SparkNet patches applied cleanly. Build check passed in
`.work/build/vllm-770a0d5eab90-72c95e9a`. The release test catalogue
contained 259 gate files and 100 exclusions with zero problems.

The Linux suite ran 1,400 tests in 64.517 s, with two hardware skips.
Both passed in the [installed image](../2026-12-29-candidate-92/receipts/image-r10.json)
in 2.593 s. The build took 39 s with eight compile jobs and a minimum
of 115.9 GiB available. The runtime package digest is
`ec8db8afccd29eb9b73b6be2521d0a8b92417a4bc1210818e53bca23c8b5155a`.
Both installed Python files matched the baked sources. The runtime
loaded the prebuilt Engram ABI 10 and expert ABI 15 readers. All 180
focused cases passed with 14 warnings in 42.53 s.

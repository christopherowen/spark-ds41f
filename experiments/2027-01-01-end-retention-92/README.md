# Does an older saved end change the answer?

Base `a359b2e858f468fbbebcd8d1987346ace3350169`, candidate 92 revision 8.
Compare with PR #1553 at `2d2b4642f3ceefc762da20c21dc112f20376d518` applied to that base.
All runs use the same Flash-1214 snapshot, four-node ring on 64 KiB pages,
revision 7 image with the source package mounted read-only and the same
local weight packs. The experiment changes the retention count and the
associated early rejection together. Measure lookup cost separately.

The replay policy in revision 8 changed since the PR's original measurement.
Cover eight lengths of natural input from `docs/methodology.md`, with four
families of requests. Replay a genuine continuation, change a prompt three
tokens before its end, ask a different question earlier than that and repeat
an identical prompt. Keep histories separate with cache salts. Use 288
unrelated requests to exceed the old table capacity, with room in the new
table. Check the prompt and donor identities, token IDs, reported chosen-token
log probabilities, replayed token counts and first-token latency. Use separate
two-token timing requests without scores. Record memory, energy and errors.
Preserve all runs including failures. A genuine continuation can use the
preceding answer's decoder history. A changed question must not silently
become a continuation through retention alone.

Use control, change, change, control order. Independent starts use a fresh
engine, a retained JIT after the first launch, and distinct request salts.
Do not infer a startup improvement. Use the same pinned Sonar client
and verify all ranks' revision and image on each run. Stop the group on
failure and exclude any unverified launch.

```bash
exp=experiments/2027-01-01-end-retention-92
profile=$exp/ring.json
bin/spark --cluster-config "$profile" doctor
bin/spark --cluster-config "$profile" cluster sync
bin/spark --cluster-config "$profile" cluster sync --apply
bin/spark --cluster-config "$profile" cluster start --unqualified-shape
bin/spark --cluster-config "$profile" cache status
bin/spark --cluster-config "$profile" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$profile" doctor --live
python3 -B scripts/sonar_determinism.py http://127.0.0.1:8000 --tokens 32 --long-lines 100
python3 -B "$exp/age.py" "$capture"
bin/spark --cluster-config "$profile" cluster stop --remove
bin/spark --cluster-config "$profile" cluster stop --remove --apply
```

Check each plan before applying and skip sync if already at the target.

## Findings on revision 8

The [follow-up patch](review.patch) contains only the changes from B to C.
Apply it after combining #1553 with candidate 92 revision 8. This local
branch already contains those changes.

Use the [recorded runs](results/) for all numbers below. The unmodified PR was based on `f262e81057d`. Its equivalence test calls two lookup implementations on the same saved entries. On revision 8 the two selected exactly the same hit in 18,000 searches, with 11,364 hits. Raising the limit changes which entries survive. That requires an independent test.

| Arm | Source | Change |
|---|---|---|
| A | `b36867bff182a4c82f3363cad67b02f7caa595aa` | Revision 8 with 256 ends |
| B | `5aaf06b21597fcd533aa9cc780c90445dbf4389c` | #1553 on A, including its early rejection and 1,024 ends |
| C | `6b3f1078acf9e51efb9d0227a2023f48c324fcd4` | B with the matching rule and short-prompt search below |

Each rank used the same image `sha256:e9f585aea35ccd1ac8805b4a3ff3a33bf20e29fe27a390d26e513564847a5b1b` with its exact runtime tree mounted read-only. Source and image were checked before sending requests. The pinned Sonar client was `d430736ed3af6821bf131b711add441b155a8d68`. The client used token IDs, temperature zero, 32 generated tokens per scored probe and a separate, unscored two-token latency pass. Each row represents eight prompts repeated on each boot. The two boots check repeatability on this workload. They are too few to estimate general deployment performance precisely.

### Outcome

Keep the larger table for the next candidate trial with both repairs. Hold the original PR. The early rejection itself preserves which end is chosen on the same table. Revision 8 already misclassified edits in the last few tokens. Keeping more ends makes the problem last longer.

The [six-run comparison](results/comparison.json) checks a boot and a repeat of each revision. C ran after the paired A B B A comparison, without another control interleaved. The four request columns are mean time to first token in milliseconds after 288 unrelated requests. Each run links to its [scored and timing records](startup/). The last column links to per-rank sensor summaries.

| Run | Next turn | Repeat | Late edit | Earlier edit | Min live GiB | Workload s | Board kJ |
|---|---:|---:|---:|---:|---:|---:|---:|
| [control1](startup/control1/report.json) | 208.50 | 156.03 | 211.90 | 207.21 | 11.88 | 93.35 | [14.733](startup/control1/health.json) |
| [large1](startup/large1/report.json) | 55.66 | 8.74 | 52.54 | 170.70 | 11.91 | 85.12 | [13.458](startup/large1/health.json) |
| [large2](startup/large2/report.json) | 56.61 | 8.25 | 54.49 | 175.29 | 11.93 | 85.00 | [13.447](startup/large2/health.json) |
| [control2](startup/control2/report.json) | 209.09 | 156.43 | 212.56 | 207.72 | 11.81 | 93.28 | [14.782](startup/control2/health.json) |
| [fixed1](startup/fixed1/report.json) | 56.02 | 8.43 | 173.00 | 168.70 | 11.87 | 88.20 | [13.996](startup/fixed1/health.json) |
| [fixed2](startup/fixed2/report.json) | 57.15 | 8.57 | 174.65 | 170.97 | 11.82 | 89.59 | [14.180](startup/fixed2/health.json) |

- Across both boots of C, first-token latency relative to A fell 72.9% on genuine next turns, 94.6% on exact repeats and about 18% on both kinds of edit. The cheaper path B takes on a late edit reuses the wrong decoder history. The late edit took 174 ms on C, 54 ms on B and 212 ms on A.
- The edited prompt changed seven of eight greedy answers and all eight first reported log probabilities compared with a fresh prompt on **immediate reuse** in both A and B. After 288 other requests, A returned to the fresh result. B retained all eight discrepancies. The largest absolute difference for a common chosen token before divergence was 0.145259. C matched the fresh answer and every reported score in all eight cases, immediately and after pressure. Earlier edits and exact repeats matched throughout.
- With actual continuations, B and C agreed with the immediate reference, which uses decoder history from the prior turn. In A the aged requests instead matched fresh reconstructions. Three of the eight continuations produced different tokens between these two histories, and all eight had different scores. The repair preserves the continuation result. A fresh reconstruction measures a different history for these turns.
- Across all 32 aged probes on each C boot, all 1,024 token IDs and their chosen-token scores matched their intended histories. Within each arm the two boots agreed on every scored token. The standard 32-token determinism test passed on all six boots with the same reference digest. There was one two-row difference in how much of a continuation was cached on the scored and timing passes on B and C. The corresponding scored outputs still matched. Each timing measurement used a new set of namespaces.
- Each energy interval starts before the first donor batch, after warmup, and ends after the timed probes. These are 800 requests and 7,744 generated tokens including filler, control requests and waits. The sum of the four NVML counter differences averaged 14.76 kJ for A, 13.45 kJ for B and 14.09 kJ for C. C used 4.5% less board energy than A on this mix. This is a screen on two starts and excludes boot and wall power. No monitored engine errors or swap growth occurred.
- Raising the limit adds 768 prompt slots. At 22 KiB per slot this is 16.5 MiB per rank before scheduler metadata. The live memory samples cannot resolve that difference. No TP1 memory-saver run, forced drive recovery, alternate template, image workload on the serving engine or release qualification was attempted here. The timing observations apply only to this request mix on the four-node ring.

### The changed question

The donor asks for a numbered summary focused on item A. The probe asks for item B and adds a request for an example. The last three donor tokens are the item, assistant marker and thinking marker. The probe changes the first of those three. It is an edit to the question, even though its first mismatch lies within the four rows allowed for reopening a turn.

For the 511-token donor and 519-token question, the saved hit reaches row 508. The decoder history begins at 383 in the donor, compared with 391 for the new question's own 128-row replay. The old rule accepts row 508 because it is at least 507. With the earlier history the first chosen token's log probability moves from −0.244865 to −0.176543 and the second generated token changes. This is present in revision 8 on immediate reuse. The larger table extends it across 288 intervening requests.

A true next turn should preserve its earlier decoder rows. Its fresh reconstruction can differ under bounded replay. Compare it to the same turn served immediately. Compare independent questions and repeats to their fresh copies. Report score differences only until the first different token ID. The regular determinism check tests a different set of histories.

The repair records the end of the user prompt for both prompt and generated ends. The ordinary tail lookup and the whole-block continuation check must agree through the original question. Keep the two-token reopening allowance for the assistant and thinking markers separately from the four-row alignment tolerance. If the same end serves as both an answer and a prompt, require the longer prompt's prefix. This is a constraint on positions, with no recognition of token roles. The final two raw token positions remain ambiguous for formats without the two markers.

### Search on full tables

Revision 8 can resume a prompt up to 132 tokens before its end. At length 231 an ordinary prompt's earliest usable row can be 99. With a shared 200-token opening, every such prompt passes the PR's test at that row. The subsequent Python prefix scan still visits hundreds of near-identical prompts. For length 120, the first usable row can be 1 and every chat has the same beginning-of-sequence token.

Use the actual vLLM cache manager from `tests/v1/core/test_saved_ends.py` with simulated worker rows. The [lookup script](real.py) fills the table, then takes two medians of 60 lookups after six warmups. Run A then B on dgx3, B then A on dgx4. These are isolated scheduler costs. They do not measure an HTTP request.

When there is no preceding hashed block, a resident hit has all the blocks it needs. Any better hit must match the next pair of tokens. A tied exact prompt must match them too, since the scheduler leaves at least two rows. A resident exact hit that reaches the maximum aligned position can stop the search. Keep the normal search for drive-only hits and for tails preceded by hashed blocks, whose dense pages might be unavailable.

| Full table, 231-token case | A, µs | B, µs | C, µs |
|---|---:|---:|---:|
| New prompt, same opening | 1,636–1,640 | 5,142–5,266 | 67–70 |
| Unrelated prompt | 439–443 | 1,442–1,454 | 58–59 |
| Short unrelated prompt, 16 tokens | 177–181 | 395–409 | 11–12 |
| Exact repeat | 1,637–1,640 | 5,152–5,263 | 20–21 |

The ranges span four medians, rounded to microseconds. The raw series are [A3](results/3-first-ring-measure.txt), [A4](results/4-first-ring-measure.txt), [B3](results/3-first-verify-measure.txt), [B4](results/4-first-verify-measure.txt), [C2](results/2-verify-measure.txt) and [C3](results/3-verify-measure.txt). The 120-token shared case went from 814–821 µs on A to 2,462–2,482 on B and 51 on C.

### Checks and intermediate results

- B passed the [Linux suite](results/1-host.txt) with the two usual hardware skips. The [first focused run](results/4-affected.txt) had 166 passes and one failure. The new test expected no shared prefix after replacing token 130. Both A and B resumed exactly at 130 with the same replay start of 32. The [test correction](results/4-after.txt) at `ff82be9e2a4` checks both that boundary and a change at position 20 that must give zero reuse. All 167 tests passed without changing the engine.
- The [first search change](results/3-after.txt) at `010aa0a63f1` passed 168 tests. Looking for a new prompt with a 200-token shared opening improved to 67–72 µs, but [an exact repeat](results/2-first-verify-measure.txt) still took about 3 ms. Stopping at a resident exact hit at the cap in `ef7412927b5` reduced [that case](results/2-exact-measure.txt) to about 20 µs. The [18,000 comparisons](results/2-final-lookups.txt) check only the lookup optimization, before changing the continuation rule. The PR's [own comparison](results/2-equivalent.txt) gave the same result. Both were run with the PR's simulated block pool.
- The new edited-question test at `9c204c8e062` [failed](results/3-before-edit.txt) before the replay repair. The [complete repair](results/4-fixed-suite.txt) passed 169 focused tests in the image. [Linux](results/1-fixed-host.txt) ran 1,400 tests with two skips. The [fresh patch series](results/1-fixed-prepare.txt), [build check](results/1-fixed-build.txt), [catalogue](results/1-catalogue.txt) and profile checks passed. The catalogue covers 359 files. There is no new packaged image.
- Measurements on the original engine and PR used both orders on the same pair of hosts. The two corrected timings used dgx2 and dgx3. The 231-token case shares 200 tokens, has a single different token and then a common 30-token ending. The exact hit was the 13th inserted prompt. The tables are full. Costs will depend on where a hit occurs, lengths, keys, images and the share still in RAM. The stand-in [timings](results/lookup-stand-in.txt) are separate.

Run the simulation in the candidate checkout with the PR applied. The comparison uses the unmodified revision 8 lookup in the same process.

```bash
exp=experiments/2027-01-01-end-retention-92
pr=experiments/2026-12-31-more-saved-ends
git show b36867bff182a4c82f3363cad67b02f7caa595aa:packages/spark_ds41/spark_ds41/model/saved_ends.py > "$scratch/old.py"
python3 -B "$pr/table.py" same --old "$scratch/old.py"
python3 -B "$exp/lookup.py" "$scratch/old.py"
python3 -B -m unittest discover -s tests -p 'test_*.py'
bin/spark --cluster-config "$exp/ring.json" build prepare
bin/spark --cluster-config "$exp/ring.json" build check
python3 -B scripts/release_tests.py check .work/build/vllm-770a0d5eab90-314db37a/src/vllm 770a0d5eab903ce8c34f7fd24334cb190dabae94 HEAD
```

For each detached revision use the pinned image and mount only the corresponding package. The before-repair check selected just `tests/v1/core/test_saved_ends.py::test_an_edit_before_the_answer_opening_rebuilds_its_own_decoder_rows`.

```bash
image=spark-ds41f:exp-candidate-92-r7
d=/opt/spark-ds41f/candidate
opts=(--rm --pull=never --network=none --gpus all --entrypoint python3
      --memory=24g --memory-swap=24g -e OMP_NUM_THREADS=6 -e PYTHONDONTWRITEBYTECODE=1
      -e HF_HUB_OFFLINE=1 -v "$PWD/packages/spark_ds41:/review:ro" -w /review
      -e PYTHONPATH="/review:$d/vllm")
docker run "${opts[@]}" -v "$PWD/$exp/real.py:/extra.py:ro" "$image" -B /extra.py
docker run "${opts[@]}" "$image" -B -m pytest -q -p no:cacheprovider --disable-warnings --tb=short -rfs \
    tests/v1/core/test_{saved_ends,ced_prefix_restore,ced_prefix_window,ends_on_drive,shared_window,kv_offload_poisoned_slots}.py \
    tests/v1/worker/test_prompt_rows.py
```

The [collector](age.py) sends requests to a reserved engine. Store raw results under `startup/<run>/observations.jsonl` in the lab directory. Run [reduce.py](reduce.py) in that directory with `control1 large1 large2 control2` and separately with `fixed1 fixed2`. It checks cold, donor and immediate replies within each comparison. The [health check](health.py) reads each rank's quarter-second NVML samples and engine log. The start and end of the measured interval are in the report's `workload` field. [compare.py](compare.py) runs on the included reductions and checks input, fresh and donor hashes across all arms. The response digest includes the prompt hash, token IDs, reported log probabilities and streamed output hash.

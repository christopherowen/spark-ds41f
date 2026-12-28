# Repeatability at temperature 0 on one and two Sparks

Base: candidate 91 r2 (`89b80720d91`). Nodes: sp3 (rank 0) and sp4 (rank 1), 2026-12-27 and 28, times in UTC.

## Questions

1. Does candidate 91 still give different answers to one prompt at temperature 0 on `tp1` and `tp2-switched`?
2. Does the change in pull request 1506 cure it?
3. What does the cure cost in speed?

A change passes when no prompt gets two different answers in any of its runs, on two boots, and it is not slower than the
base. The fault is rare on a fresh engine, so a clean fresh run alone proves nothing.

## What the pull request says

A request can be scheduled with `non_draft = 0` and `bonus = 1`. `adaptive_offsets` then gives it one more logits row
than its query range holds, `combine_sampled_and_draft_tokens` puts the first row into the request before it, and the
commit reads the wrong row. The change counts at most `non_draft` bonus rows: five lines in `adaptive_offsets_kernel`
(`sampling/tilelang_inputs.py`). `pr1506.patch` holds them unchanged.

## The report on `tp1` was the benchmark's hash, not the engine

Candidate 90 was reported to give 8 different answers in 8 samples on `tp1` and 4 in 4 on `tp2-switched`. On `tp1` the
text is the same every time.

- Since candidate 90 (`0059-Preserve-reasoning_content-and-tolerate-length-trunc.patch`) the server sends the
  reasoning twice in every chunk, as `reasoning_content` and as `reasoning`.
- Sonar's `stream_request` (`sonar/matrix.py`, pinned `d430736e`, and its `main` on 2026-12-28) joins both fields of
  each chunk before it hashes. Its hash therefore depends on where the chunks end, and that depends on how many drafts
  each step accepted.
- `tp1` prices a draft row by measured step times (`online_row_cost` in `adaptive_verification.py`, one rank with expert
  slots only), so its chunks end elsewhere on every run. On `tp2-switched` they also vary, less often.
- `bench_hash.py` sends the benchmark's own request and hashes it both ways. On candidate 90 on `tp1`: 4 different
  hashes for 4 requests by the benchmark's way, 1 by the text (`runs/tp1-c90-1-hash.txt`).
- In the recorded runs (`experiments/2026-12-26-resident-experts-gpu-memory/runs/`) all "different" answers have the
  same length: 2,754 and 2,216 characters on `tp1`, 2,688 and 2,272 on `tp2-switched`. Their text was not kept, but
  candidate 91 on `tp2-switched` gives answers of the same two lengths, one text each, and two of its hashes
  (`2608d3a1`, `6c325d70`) are among those recorded as different (`runs/tp2-base-1-hash.txt`).

`bin/spark bench` reads the same hash (`batch_invariance_problems` in `spark_ds41f/bench.py`), so its "not repeatable"
says nothing about the engine until Sonar hashes one field.

## The cause on two Sparks

The two nodes ran the drafter with different mask embeddings.

- `embed_tokens` is split over two nodes. The mask token (128799) is in node 1's half, so node 0 gets its embedding
  only from the sum over both nodes. The drafter keeps that embedding and puts it in every masked position.
- The engine makes it twice at start: in the warm-up, and again in `DFlashSpeculator.capture()` just before the
  drafter's graphs are captured. The second time node 0 got 5,120 zeros, on every boot.
- The target's graph capture leaves a sum half done. Between the recorded pieces, capture runs the expert slots for
  real (`_run_breakable_slot_cache`), and that sends this node's part to the other. The sum that takes it is only
  recorded. The next real sum finds its sequence number already sent, and each node reads the left-over zeros as the
  other's part. That next sum was the one for the mask embedding.
- `tp2-curetrace-2` shows it in the raw buffers: before the first sum after capture is called (sequence 1924),
  both nodes already hold the other's flag for 1925 with zeros beside it. A test sum of 1 and 2 then gives 1 on node 0
  and 2 on node 1. The same sum right after it gives 3 on both.

What follows from it in serving:

- The drafts still agree, because the drafter's logits are gathered over the nodes. The confidences do not: from the
  second position on they differ by a nearly fixed amount.
- `copy_apply_kernel` (`sampling/tilelang_copy.py`) puts copied tokens in place of the drafter's from the first position whose
  confidence is low, and each node decides from its own confidences. Where the two sides of the threshold fall on
  different nodes, the nodes verify different draft tokens. The summed logits are then wrong, the nodes accept different
  numbers of tokens, and the request's state is damaged from there on.

Two commits of 2026-12-18 brought it in: `36c413a2ce3` lets the expert slots send their part themselves, also during
capture, and `26497c19f0a` makes the mask embedding again in `capture()` and adds the choice by confidence. So release
1221, candidates 87 to 91 and `main` contain all three parts, and release 1214 none (read from the tags). Release 1221 was
also run: its source trees on `tp2-switched` with a line that prints the mask embedding after capture. Node 0 had 5,120
zeros of 5,120, node 1 none (`runs/tp2-r1221mask-1-probe.txt`).

Only shapes with expert slots and more than one rank leave the sum half done: `tp2-direct` and `tp2-switched`. `tp3`
splits the same table but has no expert slots. `tp4` and larger hold the whole table on each node.

## `exp/2026-12-27-stop-drafts-at-end` meets the same fault

That record (`0eddb5d2a14`) reports `check.py` failing on `tp2-switched`: 2 and 9 wrong answers on its base, 10, 10 and 6
with its change. The base and the changed engine give two answers to the 67-token prompt after serving. They are, token for
token, the two answers of `tp2-trace-2` here, parting at token 43. So it is this fault.

Its change has no path to make the fault more frequent in those runs, read from the code:

- The nodes part when `copy_apply_kernel` chooses the draft tokens. The change acts later, in
  `combine_sampled_and_draft_tokens_kernel`, and only on which rows are live.
- All requests of `check.py` and `near.py` have `ignore_eos` and no stop ids, so their stop columns are all -1 and cut
  nothing. Steps without a cutoff now take the kernel's dead-row form with a cutoff of minus infinity, which keeps every row.
- With stop ids, nodes that already hold different draft tokens can also cut at different places. That follows from the
  fault and does not start it.

The counts agree with that. Only the first base run was on a fresh engine, which rarely fails. After serving, the base
gave 9 and the change 10, 10 and 6.

## The cure

`capture_sum.patch`, applied to the package on this branch: `DFlashSpeculator.capture()` first runs one small sum whose
result nobody uses. It takes the left-over part, and the mask embedding is then right on both nodes.

`test_drafter_capture_takes_the_exchange_the_target_left_open` (`test_worker_and_cudagraph_seams.py`) runs the capture
with one and with two ranks. Without the cure the two-rank case fails on the value of the mask embedding.

## Arms

All arms run the r6 image with a `spark_ds41` built by `setup.sh` from `89b80720d91` and the patches here, mounted over the
image's. `-trace` arms add `trace.patch`, which writes each step's rows, drafts and logits while `trace/on` exists.

| Arm | Package |
|---|---|
| `base` | candidate 91 r2 |
| `fix` | with `pr1506.patch` |
| `cure` | with `capture_sum.patch` |
| `c90` | none: `spark-ds41f:exp-candidate-90-r10k` as built, on `tp1` only |
| `r1221mask` | none but `mask_probe.patch`: `spark-ds41f:exp-tilelang-prefill-r13z12`, which has release 1221's source trees |

## Commands

```bash
setup.sh COMMIT                       # on each node: checkout and packages
boot.sh tp2-base                      # bin/spark cluster start --replace --change-shape --unqualified-shape --empty-kv-cache --apply
run.sh tp2-base-1 [check|short|mid|late]   # one boot's requests, always in this order
chain.sh AFTER TAG[:MODE] ...         # boots one after another
trace_ranks.py R0 R1                  # request steps in which the two nodes hold different values
trace_same.py STEPS                   # committed rows seen again: their logits must be equal
collect.py out results.json
```

## What each run asks

1. `bench_hash.py`: the benchmark's request, hashed three ways.
2. `solo.py`: the benchmark's prose and code questions at one and four streams, 40 answers, on the fresh engine.
3. `mixed.py`: 40 prompts four times under load, 160 answers.
4. `solo.py`, `repeat.py` (76 answers) and `mixed.py` again, on the engine that has served.
5. `check.py` (`experiments/2026-12-24-saved-prompt-end/`), 24 prompt lengths, on the second boot of each `tp2` arm and the
   third of each `tp1` arm.

Three counts matter:

- **unlike**: an answer that differs from the other answers to the same prompt. This is the fault.
- **wrong**: an answer whose token is not the best one when the whole text is judged by one prefill. It also counts steady
  near ties, where decode and prefill rank two tokens differently by under 1 logit but every answer is the same.
- **wrong and varying**: the wrong answers to prompts that got more than one answer in the same step. This is the fault
  without the steady near ties, and it counts a prompt whose answers are mostly wrong in full.

`check.py` counts for itself: an answer that differs from the same tokens asked cold or alone.

## Results on two Sparks (`tp2-switched`)

Each boot gives 476 answers; `check.py` ran on the second boot of each arm, after them. Release 1221 was booted once.

| Boot | unlike | wrong and varying | `check.py` wrong |
|---|---|---|---|
| base 1 | 11 | 19 | - |
| base 2 | 6 | 16 | 6 (lengths 67, 258, 387, 8196) |
| release 1221 | 7 | 14 | - |
| pull request 1506, 1 | 11 | 19 | - |
| pull request 1506, 2 | 10 | 18 | 13 (lengths 67, 257, 258, 387, 32771) |
| cure 1 | 0 | 0 | - |
| cure 2 | 0 | 0 | 0 |

- Every boot without the cure went wrong under the first mixed load and again after serving. All forty answers of the
  benchmark's own two questions were right on every boot, so `bin/spark bench` does not see this fault.
- In `repeat.py` the 67-token prompt got a wrong answer 11 times in 13 on all four boots of the base and the pull request's
  change, and 10 times in 13 on release 1221. The 257-token prompt failed 2 or 3 times in 13 on three of those four boots.
  Length 64 did not fail here.
- Release 1221 sends the reasoning in one field, and there the benchmark's hash equals the text's hash, whatever the number
  of chunks (`runs/tp2-r1221mask-1-hash.txt`). That confirms the explanation of the `tp1` report from the other side.
- The steady near ties are the same in every arm: 7 prompts, 28 answers per mixed load.

What the traces say (two nodes, request steps in which the nodes hold different drafts, positions or tokens):

| Traced boot | request steps | nodes differ | same rows, other logits |
|---|---|---|---|
| base (`tp2-trace-2`) | 14,365 | 50 | 43 of 3,129 |
| pull request 1506 (`tp2-fixtrace-1`) | 9,506 | 26 | 19 of 2,612 |
| first idea (`tp2-curetrace-1`) | 6,613 | 22 | 39 of 2,599 |
| second idea (`tp2-curetrace-2`) | 7,204 | 0 | 0 of 3,075 |
| the cure (`tp2-curetrace-3`) | 10,441 | 0 | 0 of 3,085 |

The first idea (`881fa6dfaae`) waited for each node's lookup before the sum. It rested on a wrong guess at the cause and
changed nothing. The second (`dd9435dace2`) kept the mask embedding of the warm-up. It works, but it leaves the exchange open
for whichever sum comes next, so the cure takes that part instead. Neither is in the package on this branch.

`non_draft` was never 0 in the traced steps of any arm (5,726 on the base, 3,107 with the pull request's change), and the
runner asserts against it. The pull request's own kernel test does show that the old kernel miscounts if such a row is given
to it (`runs/prtest-base.txt`, `runs/prtest-fix.txt`). So the change closes a case that serving does not reach.

The four settings the pull request lists were not varied: the cause was found without them.

## Results on one Spark (`tp1`)

No prompt got two different answers on any boot, and the pull request's change makes no difference to answers or speed.

| Boot | answers | unlike | wrong and varying | `check.py` wrong |
|---|---|---|---|---|
| base 1, 2 | 200 each | 0 | 0 | - |
| base 3 | 200 | 0 | 0 | 0 |
| pull request 1506, 1 and 2 | 200 each | 0 | 0 | - |
| pull request 1506, 3 | 200 | 0 | 0 | 0 |
| base, traced, with the served steps | 476 | 0 | 0 | - |
| base, traced, stopped after the first mixed load | 200 | 0 | 0 | - |
| candidate 90 as built | 40 | 0 | 0 | - |

- The untraced boots stop after the first mixed load. The traced boot (`tp1-trace-1-sp4`) went through all steps, and
  `check.py` ran after a mixed load on both third boots.
- 0 of 3,176 rows seen again in the traced boot had other logits.
- Steady near ties: 8 prompts, 32 answers per mixed load, in both arms.

| | base, 3 boots | pull request 1506, 3 boots |
|---|---|---|
| prose, 1 stream, tok/s | 18.4, 18.5, 18.5 | 18.4, 18.7, 18.6 |
| prose, 4 streams, tok/s | 67.9, 68.6, 67.9 | 67.7, 69.2, 68.3 |
| code, 1 stream, tok/s | 22.1, 22.1, 22.1 | 22.0, 22.2, 22.1 |
| code, 4 streams, tok/s | 85.7, 84.9, 85.2 | 84.6, 84.9, 85.3 |
| mixed load, s | 239.8, 239.8, 241.3 | 240.5, 238.8, 241.2 |

## Speed on two Sparks

tok/s on the benchmark's two questions, and seconds for the 160 answers of a mixed load; both boots of each arm.

| | base | pull request 1506 | cure | cure against base |
|---|---|---|---|---|
| fresh, prose, 1 stream | 41.9, 42.0 | 41.9, 41.9 | 42.4, 42.5 | +1.2% |
| fresh, prose, 4 streams | 146.0, 145.7 | 145.2, 145.5 | 152.2, 152.3 | +4.4% |
| fresh, code, 1 stream | 55.5, 55.4 | 55.2, 55.3 | 63.6, 63.7 | +14.8% |
| fresh, code, 4 streams | 196.0, 195.9 | 195.4, 195.6 | 204.0, 204.4 | +4.2% |
| served, prose, 1 stream | 39.2, 39.2 | 39.1, 38.1 | 39.3, 39.6 | +0.6% |
| served, prose, 4 streams | 141.3, 141.3 | 140.8, 139.3 | 148.4, 148.6 | +5.1% |
| served, code, 1 stream | 52.4, 52.5 | 52.0, 51.0 | 61.0, 60.8 | +16.1% |
| served, code, 4 streams | 176.6, 178.3 | 178.4, 171.2 | 189.2, 189.9 | +6.8% |
| mixed load, first | 92.1, 92.1 s | 92.4, 92.6 s | 89.9, 89.5 s | 2.6% shorter |
| mixed load, after serving | 86.9, 86.7 s | 87.2, 87.0 s | 84.5, 84.2 s | 2.8% shorter |

The cure costs nothing and gains speed, because the drafter's positions are right on both nodes and more drafts are
accepted: 2.87 to 2.96 tokens per step against 2.59 on one chat stream (traced boots). The rates are whole-request rates of
this experiment's own client, for comparing the arms with each other only.

## Tests

- The new test alone: without the cure the two-rank case fails and the one-rank case passes; with it both pass. The whole
  file passes with the cure, 113 tests (`runs/unittest-cure.txt`). An earlier log (`runs/unittest-capture-sum.txt`) lost its
  last lines to a filter.
- The pull request's test on its own change and on the base: `runs/prtest-fix.txt`, `runs/prtest-base.txt`.
- `bin/spark doctor` on sp3: configuration OK (`runs/doctor.txt`).

## What went wrong on the way

- 22:33 on the 27th: I interrupted my own `cluster start` on sp3. Its rollback started the older container that had been
  stopped there, one rank of a four-node group another session held. I stopped it after 80 seconds; it never joined its group.
- A few small result files were copied from sp3 and sp4 while the first `tp1` boots were under load (about 00:46). The
  `tp1` times of both arms agree within 1%.
- Boots `tp2-trace-4`, `-5` and `-6` were probes of the sum itself and gave no answers to count. `tp2-trace-4x` is the
  request script of `tp2-trace-4`, which ran on against a stopped engine.

What these boots changed on sp3 and sp4 outside this experiment's folder: `--empty-kv-cache` cleared the saved
conversations, new kernels and about 300 GB of `tp1` expert files are in the shared cache, and the older stopped
`spark-ds41f` containers were replaced.

## Where the raw files are

`runs/` has every step's printed result and `results.json` the counts and speeds per boot, stopped runs included. The full
answers, boot logs and step traces (32 MB) are on sp3 in `~/spark-lab/evidence/2026-12-28-temp0-repeatability/`: `sp3.tgz`
(sha256 `ca40e20e06dd…`) and `sp4.tgz` (`63f01b74521a…`). The nodes' kernel, driver and images are in `runs/nodes.txt`: 4 KiB
pages on both, so nothing here was run on the 64 KiB kernel.

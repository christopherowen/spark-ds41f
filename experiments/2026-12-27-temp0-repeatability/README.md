# Repeatability at temperature 0 on one and two Sparks

Base: candidate 91 r2 (`89b80720d91`). Nodes: sp3 (rank 0) and sp4 (rank 1), 2026-12-27 and 28, times in UTC.

## Questions

1. Does candidate 91 still give different answers to one prompt at temperature 0 on `tp1` and `tp2-switched`?
2. Does the change in pull request 1506 cure it?
3. What does the cure cost in speed?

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
- `out/tp2-curetrace-2` shows it in the raw buffers: before the first sum after capture is called (sequence 1924),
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
1221, candidates 87 to 91 and `main` contain all three parts, and release 1214 none (read from the tags).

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
| `c90` | none: `spark-ds41f:exp-candidate-90-r10k` as built |

## Commands

```bash
setup.sh COMMIT                       # on each node: checkout and packages
boot.sh tp2-base                      # bin/spark cluster start --replace --change-shape --unqualified-shape --empty-kv-cache --apply
run.sh tp2-base-1 [check|short|mid]   # one boot's requests, always in this order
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
5. `check.py` (`experiments/2026-12-24-saved-prompt-end/`), 24 prompt lengths, on the second boot of each `tp2` arm.

Two counts matter:

- **unlike**: an answer that differs from the other answers to the same prompt. This is the fault.
- **wrong**: an answer whose token is not the best one when the whole text is judged by one prefill. It also counts steady
  near ties, where decode and prefill rank two tokens differently by under 1 logit but every answer is the same.

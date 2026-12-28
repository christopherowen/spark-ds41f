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

Candidate 90 was reported to give 8 different answers in 8 samples on `tp1` and 4 in 4 on `tp2-switched`. The text was
the same every time. In the recorded runs (`experiments/2026-12-26-resident-experts-gpu-memory/runs/`) all "different"
answers have the same length: 2,754 and 2,216 characters on `tp1`, 2,688 and 2,272 on `tp2-switched`.

- Since candidate 90 (`0059-Preserve-reasoning_content-and-tolerate-length-trunc.patch`) the server sends the
  reasoning twice in every chunk, as `reasoning_content` and as `reasoning`.
- Sonar's `stream_request` (`sonar/matrix.py`) joins both fields of each chunk before it hashes. Its hash therefore
  depends on where the chunks end, and that depends on how many drafts each step accepted.
- `tp1` and `tp2` price a draft row by measured step times, so their chunks end elsewhere on every run. `tp4` does not,
  so its hash stayed the same.
- `bench_hash.py` sends the benchmark's own request and hashes it both ways. On candidate 90 on `tp1`: 4 different
  hashes for 4 requests by the benchmark's way, 1 by the text (`runs/tp1-c90-1-hash.txt`).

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
- Candidate 90 began to choose copied draft tokens from each node's own confidences. Where the two sides of the
  threshold fall on different nodes, the nodes verify different draft tokens. The summed logits are then wrong, the
  nodes accept different numbers of tokens, and the request's state is damaged from there on.
- Both halves of the fault are older (`36c413a2ce3` and `26497c19f0a`, 2026-12-18). They did no visible harm before that.

Only shapes with expert slots and more than one rank leave the sum half done: `tp2-direct` and `tp2-switched`. `tp3`
splits the same table but has no expert slots. `tp4` and larger hold the whole table on each node.

## The cure

`capture_sum.patch`, applied to the package on this branch: `DFlashSpeculator.capture()` first runs one small sum whose
result nobody uses. It takes the left-over part, and the mask embedding is then right on both nodes.

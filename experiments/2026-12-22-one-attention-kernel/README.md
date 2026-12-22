# One sparse attention kernel on every node count

- Base commit: `9830f9e1cc5` (candidate-88 `r6` with both in-memory Engram fixes).
- Shape: `tp8-switched`. On six and seven nodes, any node that holds 8 heads changes kernel too.
- Variable: the kernel that runs 8 heads per node.
- Status: **the change has not run on a GPU.** Site runs of the base image place the mismatch in the 64-head
  prefill path on eight nodes. That its attention kernel is the part responsible comes from the code.

## Fault

With the Engram fixes, `tp8-switched` still gives two results for one greedy prompt, depending on how its
prefill was batched. The first token's probabilities change where a step reaches 409 tokens, the length
from which prefill is split across eight nodes.

Eight nodes had an attention kernel of their own (`sparse_mla_fwd_v41_tp8_transposed`):

| Step | Heads per launch | Kernel | Keys per chunk (`block_I`) | Chunks per segment |
|---|---:|---|---:|---:|
| Decode, prefill under 409 tokens, prefill beside decode rows | 8 | eight-node | 64 | 2 |
| Split prefill on encoder layers | 64 | shared | 32 | 4 |

`sparse_mla.py` states that `block_I` and `segment_chunks` are part of the arithmetic: the running
maximum, the rescaling and the BF16 weights are taken once per chunk. The documented update in plain
FP32/BF16/E4M3 arithmetic, 300 random heads of 128 keys and 64 of the 512 coordinates:

| Compared | Values that differ, 32 against 64 keys per chunk |
|---|---:|
| BF16 output | 15.7% |
| After the E4M3 cast, which WO-A reads | 1.9% |
| Repeat with the same chunk size | 0 |

Two builds had only half of this. Candidate-86 has the eight-node kernel, but splits prefill by heads, so
every step uses it. Release 1214 has neither. The 64-head path came with candidate-87.

A site run on `tp8-switched` (one boot of the base image) raised the one-shot all-reduce capacity from 4 to
32 MiB, which moves the start of split prefill from 409 to 3,273 tokens. First tokens then fell in one class
and every bench point gave one output. Its 32 identical streams stayed slower than on release 1214, so that
gap has another cause and this change is not expected to close it.

Two earlier boots of the base image at 4 MiB narrow it further. The bench keeps each request's time to first
token and output hash, which show the requests that were prefilled in one step (first tokens within 15 ms):

| Prefill step | Path | Groups | Output |
|---|---|---:|---|
| Alone, under 409 tokens | 8 heads | 33 | same as a solo request |
| Alone, 409 tokens or more | split, 64 heads | 44 | the second result |
| Beside decode rows, 409 tokens or more | split, 8 heads | 17 | same as a solo request |

So splitting by itself does not change the result; the 64-head path does. It also explains the long prompts.
Chunks of 4,096 tokens or more run in steps of their own, so a 5,230-token prompt takes the 64-head path
alone and beside 8 streams, and gave one text. The 1,463 tokens that a 34,231-token prompt leaves after its
first 32,768 do run beside decode rows, and it gave two.

Four nodes are the control: the recorded 1221 run on `tp4-ring` has the same 409-token threshold and the same
64-head path, and its start groups of 544 to 2,400 tokens all gave the solo text. What remains specific to
eight nodes is the 8-head kernel and the output projection split over eight ranks. Check 1 covers both.

## Change

The eight-node kernel and its route are removed. Eight heads run padded in the shared kernel's 16-head
block, as they did in 1214. They take the 16-head row cutoffs, since the block is the same size.

Half of that block is padding, so the attention launch may be slower than the kernel it replaces. That
has not been measured. Four nodes and fewer hold at least 16 heads each and are not changed.

## Build

`tp8-switched.json` is the arm of `2026-12-22-resident-engram-rows` with this folder's lock. Only the
package differs.

```bash
CFG=experiments/2026-12-22-one-attention-kernel/tp8-switched.json
bin/spark --cluster-config "$CFG" build prepare
bin/spark --cluster-config "$CFG" build image --apply
```

## Checks done, without a GPU, in the `r6` image

- `test_sparse_mla_plans_share_one_arithmetic`: passes, and fails on the base.
- The three 8-head kernels of the default plan compile for SM121.

## Checks to run

1. On one GPU, in `packages/spark_ds41`:
   - `pytest tests/kernels/attention/test_deepseek_v41_tilelang.py -k sparse_mla`. The new
     `test_sparse_mla_bits_do_not_depend_on_heads_per_node` compares 8, 16 and 32 heads per node with the
     64-head kernel, bit for bit.
   - `pytest tests/models/test_deepseek_v4_1_attention.py -k full_heads_wo`. It covered four nodes only
     and now covers eight.
2. On `tp8-switched`, two boots: first-token probabilities of one prompt just below and just above 409
   tokens, which should be equal; the 32-stream bench, which should give one output per prompt; and a
   34,000-token prompt alone and beside 8 streams, which should give one text.
3. Decode step time at 1 and 32 streams and prefill at 32K, against the base arm, for the cost.

If the first check passes and the second does not, another part of split prefill also rounds
differently on eight nodes.

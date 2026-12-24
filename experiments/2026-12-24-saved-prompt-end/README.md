# Continue a cached prompt from its exact end

**Status: written, not built, not run on a GPU.** Base: `122d3c3e202` (candidate-88 r9). All of it is in `packages/spark_ds41`; vLLM, SparkNet, TileLang and NCCL are r9's.

A prompt whose every token is cached still recomputes the tokens past its last whole block, up to 256 of them. That is vLLM's block rule, not a limit of the hardware: the pages of those tokens are there. In release 1221's SparkModelBench run, a 32,768-token prompt sent again reused 32,512 tokens and its first token took 0.29 s.

## The two changes

| Commit | A cached prompt | Rows computed |
|---|---|---:|
| r9 | goes back to a block boundary | 1 to 256 |
| `fdbdf38502f` | continues from where the cached prompt or answer ended | 2 or 3, plus whatever is new |
| `1225e611dfd` | when it is an exact repeat, gives its first token without running the model | 0 |

**Where a sequence ended.** The scheduler remembers the last 256 ends of prompts and answers, and the blocks that hold their tails. A hit is the whole blocks plus that tail. vLLM's own copy-on-write then gives the request its private copy of the partly filled block. The CED decoder's window, the compressor's ring and the drafter's context come with it.

**The first token of a repeat.** Each worker keeps the last row of those prompts: its hidden state, the sink detector's column and, for odd prompts, the compressor's pair row. The step samples from that row.

Nothing is pinned. A tail counts as free memory once its requests are gone, and its end is forgotten when the block is handed out again.

**No switch.** Both are the only path.

## When a repeat still computes 2 or 3 rows

- another request is in the same step
- its last rows begin a new 128-token block: lengths 1, 2 or 3 past a multiple of 128

## What stays as in r9

- Requests with images, a LoRA adapter, prompt embeddings or prompt logprobs.
- The first request after a restart. The table is in memory, so a conversation restored from NVMe goes back to a whole block once.
- After a prompt, the sink detector holds the first token until the next decode step. A repeat still waits for that one step.

## Expected, not measured

| First token of a repeat | Model time |
|---|---:|
| r9, up to 256 rows | 170 to 230 ms |
| 2 or 3 rows | 46 to 60 ms |
| no model pass | 10 to 15 ms |

Add the time to tokenize the prompt and look it up. That part grows with the prompt and is not changed here.

## Checked, on a laptop only

- **The scheduler half** ran against upstream's real block pool and KV managers at the pinned revision, without our vLLM patches and with small stand-ins for the imports it lacks. Random conversations were stored, repeated, continued and evicted. No request read a row that was not its own history, and no block or slot leaked.
- **16 faults** put into that code on purpose. The tests catch all 16.
- **The host test suite:** 1,331 tests. The 4 that fail also fail on r9: two in `test_mid_cut` (the laptop's Python) and two in `test_source_locks` (older experiments).
- **`check.py`** against a stand-in server: it passes right answers and fails a server that gives a prompt another prompt's last row.

## Not run

Everything that needs PyTorch or a GPU: the worker, model and drafter half of the second commit, their tests, the image build and every boot. New or changed tests, all in `packages/spark_ds41/tests`:

- `v1/core/test_saved_ends.py`
- `v1/worker/test_prompt_rows.py`
- `models/test_deepseek_v4_1_layer_segments.py`
- `v1/spec_decode/test_dflash_dcp.py`

## To queue

Do none of this on a node while a window or a benchmark is running there, including builds and CPU-only tests.

**In the next candidate:** take both commits, build and test as usual, and add `check.py` to the gate the way `gate-tp4.json` does. The lock and profiles here are then not needed.

**On its own**, from the published commit:

```bash
bin/spark --cluster-config experiments/2026-12-24-saved-prompt-end/tp4.json build prepare
bin/spark --cluster-config experiments/2026-12-24-saved-prompt-end/tp4.json build check
bin/spark --cluster-config experiments/2026-12-24-saved-prompt-end/tp4.json build image --apply
```

Then the release tests (`docs/release-benchmark.md`), and:

```bash
bin/spark candidate queue tp4-ring experiments/2026-12-24-saved-prompt-end/gate-tp4.json --apply
bin/spark candidate queue tp4-ring experiments/2026-12-24-saved-prompt-end/qualify-tp4.json --apply
```

The gate runs `check.py` on this build and then on r9, for the difference. The first cached prompt after a boot also compiles vLLM's block-copy kernel, so expect one slow first token.

`check.py` compares every cached answer with a cold one, at 20 prompt lengths from 256 to 32,858 tokens: repeats, the same length with another last token, the next chat turn, one token more or less, and four repeats beside running requests. `--deep` adds 131K.

## Reading it

| Result | Ship |
|---|---|
| No wrong answers, `no_model_pass` well below `model_pass`, both below r9 | both commits |
| Only `repeat` or `near` is wrong, and only where `model_pass` is false | the first commit: the kept row is wrong or not the prompt's own |
| `repeat` or `near` is wrong elsewhere too | neither |
| `next` or `short` is wrong | neither: a request read a stale tail |
| `crowd` alone is wrong | neither until it is explained |
| `no_model_pass` and `model_pass` are level | the first commit; the skip is not being taken |
| Decode, cold prefill or free memory moves in the release suite | neither until it is explained. Nothing here touches them |

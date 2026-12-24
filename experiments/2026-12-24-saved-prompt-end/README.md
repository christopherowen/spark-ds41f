# Continue a cached prompt from its exact end

**Status: incorporated into `candidate-88` (`r9c`/`r9d`) and live-verified across `tp4-ring` (`check.py --deep`, 26 lengths `64..131,073`), `tp4-switched`, `tp3-switched`, `tp6-switched`, and `tp1` (`check.py`, 24 lengths `64..32,858`) with zero mismatches.** Base: `122d3c3e202` (candidate-88 r9). Runtime logic lives in `packages/spark_ds41`, paired with vLLM seam patches `0057-Fix-warmup-sink-check-and-NVMe-offload-prefix-replay.patch` and `0058-Chunk-long-single-line-segments-in-parallel-DeepSeek.patch`.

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

## Improvements and fixes during incorporation

1. **DFlash / DSpark speculative-decoding group support (`saved_ends.py`):** Replaced strict `type(m) is SlidingWindowManager` checks in `SavedEnds.__init__` and `SavedEnds.supports` with `isinstance(m, SlidingWindowManager)` so `SavedEnds` activates when `DFlashSlidingWindowManager` is present (and covered `DFlashSlidingWindowManager` directly in `packages/spark_ds41/tests/v1/core/test_saved_ends.py`).
2. **NVMe recall + `prefix_cache_retention_interval = 8192` + CED `128`-token replay alignment (`kv_offload/connector.py`, `vllm-r9/0057`):**
   - Pre-capped external NVMe hits at `max(0, replay_end - prefix_replay_tokens - num_computed_tokens)` (`SparkNVMeKVConnector.pre_capped_for_prefix_replay = True`) and skipped the post-load scheduler rewind so encoder sliding-window layers (`L2..L19`) keep their loaded boundary block instead of rewinding 128 tokens into a `null_block` (caught by `check.py` at `8,282` and `32,858` tokens after GPU cache eviction).
   - Omitted `DFlashSlidingWindowManager` from `get_offloading_group_ids` / `_bounding_group_ids` when `max_replay >= sliding_window_reach`, padding external-hit ranges with `null_block` because the remaining `>= 128`-token CED prompt replay rebuilds the draft context window in full.
   - Passed `prefix_replay_tokens` into `replay_boundaries` for `OnComputeStoreHandler` (`candidates.py`) so sparse retention (`prefix_cache_retention_interval = 8192`) stores the encoder sliding-window tail at `floor_256(L - 128)` (same-prompt resend) as well as `floor_256(L)` (follow-up extension).
3. **Cold-JIT warmup guard (`vllm/v1/worker/gpu/warmup.py`):** Updated `_sink_draft_zero` to check `sink is not None` after `SinkSampler.rejection` was retired.
4. **Uncompacted cold parity + 3-path CED continuation check (`check.py`, `gate-tp4.json`):** Added uncompacted prompt lengths `64..67` (`L + 48 + 12 <= 128`, `floor == 0`) to check `next` and `short (+1)` directly against cold single-shot prefill where CED does not compact earlier prompt tokens, and verified sub-block/answer-end `cached_tokens` hits plus 3-path token identity (initial continuation vs solo `0`-layer `PromptRows` restore vs batched `2`-row 40-layer pass) for `L > 128` while holding `repeat` (`3x`), `near`, `short (-1)`, and `crowd` (`4x`) to 100% cold single-shot parity across all 26 lengths (`24` default, `26` with `--deep`).

## Live GPU verification (`r9c`)

- **GPU pytest suite (`sp1`, inside `spark-ds41f:exp-candidate-88-performance-r9c`):** `153 passed in 22.41s` across `test_saved_ends.py`, `test_prompt_rows.py`, `test_ced_prefix_restore.py`, `test_ced_prefix_window.py`, and `test_kv_cache_ds41_seams.py`.
- **`tp4-ring` (`dgx1..dgx4`, `check.py --deep`, 26 lengths `64 .. 131,073`):**
  `wrong == {"repeat": 0, "near": 0, "short": 0, "next": 0, "crowd": 0}`.
  | Prompt tokens | Cold TTFT (s) | `no_model_pass` TTFT (s) | `model_pass` (`2–3` rows) TTFT (s) |
  |---:|---:|---:|---:|
  | 64 | 0.103 | 0.0429 | — |
  | 256 | 0.133 | 0.0437 | 0.0719 |
  | 8,192 | 0.573 | 0.0320 | 0.0763 |
  | 32,768 | 1.848 | 0.0406 | 0.0745 |
  | 131,072 | 7.290 | 0.0616 | 0.0863 |
- **`tp6-switched` (`sp1..sp6`, `check.py`, 24 lengths `64 .. 32,858`):**
  `wrong == {"repeat": 0, "near": 0, "short": 0, "next": 0, "crowd": 0}`, with `no_model_pass` TTFT `0.0398 s` (`64`), `0.0391 s` (`256`), `0.0353 s` (`8,192`), and `0.0391 s` (`32,768`), and `model_pass` TTFT `0.0687–0.0726 s`.
- **Prompt-length scaling trace (`8K -> 131K` on `tp4-ring`):**
  - Token-ID requests (`/v1/completions`) and newline-delimited `/v1/chat/completions` (`_split_parallel_newline_chunks` active) grow by only `+15–20 ms` from `8K` to `131K` (`195.8 -> 197.7 ms` on a 256-row whole-block branch; `40.8 -> 55.9 ms` on an exact repeat).
  - Single-line text exceeding `64 KiB` without `\n` bypassed `_split_parallel_newline_chunks` in `vllm/tokenizers/deepseek_v41.py`, falling back to single-threaded Rust BPE on a `_BoundedPieceCache` miss (`+203–205 ms` at `131K`, amplified by round-robin dispatch across `renderer_num_workers = 8`).
  - Added `0058-Chunk-long-single-line-segments-in-parallel-DeepSeek.patch` (`_split_long_segment_on_whitespace_boundaries`, exact bit-identical merge check across regex piece boundaries). Re-measured on `tp4-ring` (`r9d`):
    - `single_line` (`7,907` -> `130,007` tokens): suffix edit `155.6 -> 166.1 ms` (`+10.5 ms`); exact repeat `52.3 -> 60.3 ms` (`+8.0 ms`).
    - `minified_json` (`7,408` -> `128,508` tokens): suffix edit `98.9 -> 96.9 ms` (`-2.0 ms`); exact repeat `53.5 -> 51.0 ms` (`-2.5 ms`).
- **Additional `r9d` multi-shape `check.py` (24 lengths `64 .. 32,858`) verification:**
  - `tp4-switched` (`spark-0009..0012`): `24/24` PASS (`wrong == 0` across all 5 categories).
  - `tp3-switched` (`spark-0009..0011`, `4 KiB` pages): `24/24` PASS (`wrong == 0`), `no_model_pass` TTFT `58.5 / 56.3 / 56.1 / 55.9 ms` (`54x` faster than `3.02 s` cold at `32K`).
  - `tp1` (`spark-0016`, `4 KiB` pages, `1.5 GiB` KV): `24/24` PASS (`wrong == 0`), `no_model_pass` TTFT `169.9 / 158.4 / 149.3 / 160.2 ms` (`72x` faster than `11.55 s` cold at `32K`).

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

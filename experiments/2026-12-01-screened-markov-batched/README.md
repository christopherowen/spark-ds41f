# Screened Markov drafting for batched requests

- **One intended variable**: `DSparkSpeculator._sample_sequential` takes the screened Markov path for more than one
  request ([`screened-markov-batched.patch`](screened-markov-batched.patch)).
- **Patch base**: the candidate-74 series (0001..0869, released as `spark-ds41f-1126`). It is not wired into a
  `series` file.
- **Runs**:
  - The current results are on candidate-74 (2026-12-02): the candidate-74 vLLM tree mounted over `spark-ds41f:1120`,
    with and without this patch. Every change from 1120 to 1126 in that tree is Python. The 1126 image also has a newer
    sparknet, which these runs did not use. Receipts are in [`runs/c74/`](runs/c74/).
  - The first results were on `d3d40d94` (`spark-ds41f-1120`) with candidate-64's 0830..0843 mounted (0840 held out),
    in [`runs/c64/`](runs/c64/).
- **Site**: four DGX Sparks in a `tp4-ring`, kernel `7.0.0-1025-nvidia` with 4 KiB pages, `DeepSeek-V4.1-Flash-1017`,
  DSpark with 5 draft tokens and adaptive verification.

## Finding

With one request in the step, the drafter scores each draft row against the 8-bit base screen
(`screen_draft_logits_local`) and refines only the candidate tiles (`screened_markov_greedy_pairs_local`). With two or
more requests it projects the whole vocabulary shard for every draft row. In a `c=8` decode profile on candidate-64,
`vocab_packed_projection` took 16.64 ms over 14 steps.

The patch:

1. Uses the screened path when `num_reqs <= 16`, `active_steps <= 16` and `num_reqs * active_steps <= 64`. At 5 draft
   tokens that allows up to 12 requests. Up to 8 was measured.
2. For `num_reqs > 1`, screens the rows in step-major order, so each Markov step reads one contiguous `[num_reqs, ...]`
   slice.
3. Raises the floor of the screen-base scratch in `_vocab_screen_base_buffers` from 16 to 64 rows.
   - The buffer is bound at load with `rows=16` (0819), so with the new floor it is sized for 64 rows before any CUDA
     graph capture.
   - Graphs captured at different batch sizes then share it.

`num_reqs == 1` takes the same path as before.

## Unit tests (candidate-74)

`test_dspark_greedy_markov.py` and `test_deepseek_v41_tilelang_vocab.py`, with the PDL source check, on one GB10:

| Tree | Result | PDL check |
|---|---|---|
| candidate-74 | 160 passed, 6 skipped | 342 kernels, 167 with PDL, 0 violations |
| candidate-74 + this patch | 162 passed, 6 skipped | 356 kernels, 178 with PDL, 0 violations |

The two extra passes are the new test, with top-2 on and off.

The new test `test_batched_screened_markov_matches_dense_and_cudagraph_replay` builds a synthetic packed head, Markov
head and embedding table.

- At `num_reqs` 8, 1 and 5, with top-2 on and off, it compares the dense and screened paths bit for bit: draft tokens,
  runner-up tokens, top-2 margins and Markov step embeddings.
- It captures CUDA graphs at `num_reqs=1` and then at 8, and checks that the screen scratch is not reallocated, that
  replay allocates no memory, and that replay gives the same tokens.

## Microbenchmark (candidate-74)

[`probes/bench_screened_markov.py`](probes/bench_screened_markov.py) runs one rank's drafter steps on one GB10:

- vocabulary shard of 32,320 rows, hidden size 5,120, Markov rank 256, 5 draft steps, top-2 on;
- 200 timed calls per arm, in dense, screened, screened, dense order for each `num_reqs`;
- both eager calls and CUDA-graph replay are timed;
- the same script ran twice on each tree, in the order base, patched, patched, base.

CUDA-graph replay, median of the two runs per tree:

| `num_reqs` | Dense (us) | Screened, patched (us) | Patched ratio | Base tree ratio |
|---:|---:|---:|---:|---:|
| 1 | 1,191.1 | 983.3 | 1.21x | 1.22x |
| 2 | 1,201.0 | 995.9 | 1.21x | 1.00x |
| 3 | 1,209.2 | 1,007.4 | 1.20x | 1.00x |
| 4 | 1,189.6 | 1,018.7 | 1.17x | 1.00x |
| 6 | 1,198.4 | 1,039.4 | 1.15x | 1.00x |
| 8 | 1,295.5 | 1,102.0 | 1.18x | 1.00x |

- **Base tree:** the screened arm falls back to the dense path for two or more requests, so its ratio is 1.00x.
- **Ratios:** the two runs per tree agree within 0.015 on every ratio.
- **Exactness:** draft tokens and runner-up tokens are identical between the paths in every row.
- **Correction to the candidate-64 receipt:** it showed the one-request screened path as slower (0.92x). That figure
  came from a different script, which was not kept. This script shows it 1.21x faster on both trees.

## End to end (candidate-74)

Four loads in one boot, in the order unpatched, unpatched, patched, patched. All four ran the same serving config:
`garbage_collection_threshold:0.6`, prefix caching off, DSpark with 5 draft tokens and adaptive verification.

[`probes/compare_outputs.py`](probes/compare_outputs.py) sends 32 fixed prompts at concurrency 1, 2, 4 and 8. They
are greedy, 256 tokens each, against `/v1/completions`.

**Outputs:**
- The two unpatched loads matched each other 32/32 at every level.
- Both patched loads matched both unpatched loads 32/32 at every level, 8 included.

**Throughput** (tok/s):

| Concurrency | Unpatched 1 | Unpatched 2 | Patched 1 | Patched 2 | Patched vs unpatched mean |
|---:|---:|---:|---:|---:|---:|
| 1 | 156.20 | 156.02 | 155.76 | 155.35 | -0.22% / -0.49% |
| 2 | 208.51 | 208.24 | 208.73 | 208.80 | +0.17% / +0.20% |
| 4 | 269.01 | 268.38 | 268.81 | 268.97 | +0.04% / +0.10% |
| 8 | 349.93 | 349.58 | 350.12 | 349.84 | +0.10% / +0.02% |

- The two unpatched loads differ by 0.10% to 0.23%.
- At concurrency 2 to 8 the patched loads are within +0.2% of the unpatched mean.
- At concurrency 1, where the patch changes nothing, they are 0.22% and 0.49% lower.
- The median request latency at concurrency 8 is 3.390 s and 3.396 s patched, against 3.394 s and 3.398 s unpatched.

There is no measurable end-to-end gain. That fits the microbenchmark: about 0.2 ms saved per draft round, against
roughly 23.5 ms per output token at concurrency 8.

Earlier, on candidate-64, a four-node A/B/A carried this change together with the contiguous-pool change. That run
moved the `c=3` per-request median by +1.88% and the `c=8` per-request median by -1.83%. The candidate-74 runs above
isolate this change and do not reproduce either movement.

## Reproduce

Inside the `spark-ds41f` image, with the patched tree mounted at `/opt/spark-ds41f/candidate/vllm`. `--noconftest` is
needed because the image lacks `tblib`, which `tests/conftest.py` imports.

```
pytest --noconftest -p tests.kernels.deepseek_v41_pdl_sources tests/v1/worker/test_dspark_greedy_markov.py tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py
```

```
python3 probes/bench_screened_markov.py
```

Against a running server on each tree:

```
python3 probes/compare_outputs.py run --out unpatched.json
python3 probes/compare_outputs.py run --out patched.json
python3 probes/compare_outputs.py compare unpatched.json patched.json
```

## Conclusion

On candidate-74 the screened path is exact: in unit tests, in the microbenchmark, and end to end at 1 to 8 concurrent
requests over two loads. It makes the drafter's vocabulary step 1.15x to 1.21x faster at 2 to 8 requests, and end-to-end
throughput does not change measurably. Retain for more evidence: a release-suite run would show whether the drafter
saving appears anywhere in serving.

## Not done

- No Sonar or `bin/spark bench` run. The release benchmark runs on the owner's testbed.
- Nothing above 8 concurrent requests. Only `tp4-ring`, because TP3 shapes need triangle cabling not available here.
- The end-to-end runs used one boot, with two loads per arm.

# Screened Markov drafting for batched requests

- **Base commit**: `d3d40d94` (`spark-ds41f-1120`), image `spark-ds41f:1120` with the candidate-64 Python and TileLang
  patches 0830..0843 mounted read-only (0840 held out).
- **One intended variable**: `DSparkSpeculator._sample_sequential` takes the screened Markov path for more than one
  request ([`screened-markov-batched.patch`](screened-markov-batched.patch)).
- **Site**: four DGX Sparks in a `tp4-ring`, kernel `7.0.0-1025-nvidia` with 4 KiB pages, `DeepSeek-V4.1-Flash-1017`,
  DSpark with 5 draft tokens.
- **Patch base**: the patch in this folder is rebased onto the candidate-74 series (0001..0869, released as
  `spark-ds41f-1126`). It is not wired into a `series` file. The tests and benchmarks below ran on the candidate-64
  code.

## Finding

With one request in the step, the drafter scores each draft row against the 8-bit base screen
(`screen_draft_logits_local`) and refines only the candidate tiles (`screened_markov_greedy_pairs_local`). With two or
more requests it projects the whole vocabulary shard for every draft row. In a `c=8` decode profile,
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

`num_reqs == 1` takes the same path as before. The tested code lacked the `active_steps <= 16` term in the new
condition; at 5 draft tokens the term has no effect.

## Measured

Microbenchmark on one GB10, one rank's vocabulary shard (32,320 rows), hidden size 5,120, Markov rank 256, 5 draft
steps, top-2 on. Raw output is in [`runs/`](runs/).

| `num_reqs` | Full projection (us) | Screened (us) | Ratio |
|---:|---:|---:|---:|
| 1 | 1,196.24 | 1,306.22 | 0.92x |
| 2 | 1,207.49 | 1,005.95 | 1.20x |
| 3 | 1,218.72 | 1,020.35 | 1.19x |
| 4 | 1,219.54 | 1,028.48 | 1.19x |
| 6 | 1,228.56 | 1,073.38 | 1.14x |
| 8 | 1,338.27 | 1,131.33 | 1.18x |

At `num_reqs=1` the screened path is slower in this microbenchmark. The patch does not change that case: `main` already
takes the screened path there.

A second run at `num_reqs=8` split the time:

- The base screen took 810.10 us, against 1,161.34 us for the full head projection.
- The totals were 1,113.02 us against 1,306.06 us, so each draft round took 193 us less.
- Top-1 and top-2 matched the full projection exactly.

End to end there is no isolated measurement. The four-node A/B/A that carried this change also carried the
contiguous-pool change (separate PR) and 0830..0843. Its stock arms were `spark-ds41f:1120` as released. The client is
our own, not Sonar. The `c=N` rows run 32 GSM8K questions at concurrency N, greedy.

| Row | Patched vs mean of the two stock loads | Stock `a2` vs `a1` |
|---|---:|---:|
| `c=2` agg / per-request median | +0.82% / -0.36% | -0.59% / -1.06% |
| `c=3` agg / per-request median | +1.00% / +1.88% | -1.12% / +0.28% |
| `c=4` agg / per-request median | -0.34% / -0.54% | -0.84% / +1.40% |
| `c=8` agg / per-request median | +0.22% / -1.83% | -0.21% / -0.91% |
| `c=8` TTFT | -9.70% | |

The changes are about the size of the difference between the two stock loads, in both directions. The `c=3`
per-request median is 1.88% higher, and the `c=8` per-request median is 1.83% lower and below both stock loads. The
saving is about 0.2 ms per draft round, against a `c=8` time per output token of about 23.5 ms, so the expected gain is
under 1%. One A/B/A cannot separate that from noise or from the other changes in the run.

## Exactness

The new test `test_batched_screened_markov_matches_dense_and_cudagraph_replay` builds a synthetic packed head, Markov
head and embedding table.

- With top-2 on and off, it runs the drafter at `num_reqs` 8, 1 and 5 on both the dense and the screened path.
- It compares draft tokens, runner-up tokens, top-2 margins and Markov step embeddings bit for bit.
- It captures CUDA graphs at `num_reqs=1` and then at 8, and checks that the screen scratch is not reallocated, that
  replay allocates no memory, and that replay gives the same tokens.

The end-to-end greedy identity checks in the A/B/A (78/78 rows against both stock loads) ran at `c=1`, which does not
take the new path. Served outputs at `c>=2` were not compared token by token. The target model still verifies every
draft token.

## Reproduce

Inside the image with the patched tree:

```
pytest -p tests.kernels.deepseek_v41_pdl_sources tests/v1/worker/test_dspark_greedy_markov.py
```

65 passed on GB10. PDL sources: 86 kernels launched, 40 with PDL, 0 violations.

## Conclusion

The screened path is exact, and the drafter's vocabulary step is 1.14x to 1.20x faster at 2 to 8 requests. No
end-to-end gain was shown, and the `c=8` per-request median was 1.83% lower in the one combined run. Retain for more
evidence: it needs an isolated A/B on candidate-74 with Sonar, at `c=8` in particular.

## Not done

- The tests were not re-run on the candidate-74 patch. Of the patches after candidate-64, only 0850 touches these files
  (`vocab.py`), and the rebase was clean.
- The microbenchmark script was not kept; only its output is here.
- No Sonar run, no isolated end-to-end A/B, only `tp4-ring`, nothing above 8 requests.

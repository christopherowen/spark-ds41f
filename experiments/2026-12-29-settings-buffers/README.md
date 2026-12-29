# A step's sampling settings stay in place until its last kernel has read them

Base: `50d5ef3e3d9` (candidate-91 r17). One variable: the number of buffers for each sampling setting, `sampling/step_buffers.py`.
First test on dgx2, 29 December 2026, 02:13 UTC, on the proven changes (`33c4fb8b685`), image `spark-ds41f:exp-candidate-91-r12`. No engine has started with this change yet.

## Question

Kernels read temperature, draft temperature, top_p, top_k, min_p and seeds directly from host memory. Each setting had two buffers, used in turn, for
two steps in flight. The CPU prepares step N+1 as soon as the tokens of step N-1 have arrived, and writes the buffer that step N-1 used. But since each
token leaves when it is sampled, kernels of step N-1 still run after that. Can they read the settings of step N+1?

## Answer

Yes, the buffer can be rewritten under them. **This is a gap without a known wrong answer:** by reading, none could change because of it, but only
because of rules elsewhere. With three buffers
it cannot happen.

What the CPU waits for before it writes a buffer again: the copy of step N-1's tokens on the rank that sends them. What reads after that:

| Buffer | Last reader in a step | After the tokens? |
| --- | --- | --- |
| temperature, draft temperature, seeds | the drafter's first kernel (`prepare_dflash_inputs`) | **yes** |
| top_p, top_k, min_p, penalties, bias, stop and bad words | the sampler | no on the rank that sends the tokens; another rank's sampler can be later |
| grammar bitmask and its rows | before the sampler | no; the next grammar step also waits for the step between |
| block numbers, staged writes, marks for lite, LoRA and steering | before or in the target's layers | no; the tokens need every rank's layers |
| coupled temperatures, lite marks, sink rows, verification sizes, replay floors | copied to the GPU | rings of four or more, enough for three steps |

Why no answer could change: the settings are written only when a request joins, and all rows of requests that stay get the same bytes again. A changed
row belongs to a request that ended or was put back, and its late drafts are thrown away. That would no longer hold if rows were moved, packed or
cleared.

## Change

One buffer more than steps are in flight, for all sampling settings of the package: the six above, penalties, bias, stop and bad words, the thinking
budget and the count of asked token ids. Step N+1 then writes the buffer of step N-2, and everything of that step has run on
every rank before step N-1's tokens could be computed. The CPU waits for nothing; the cost is a few hundred bytes per setting.

## Test

`tests/v1/worker/test_settings_buffers.py`: 24 steps, two in flight, a drafter that is always late because the GPU has other work queued, and in every
step requests with other settings take two places. Each late read is compared with the settings of its own step.

| Commit | Result |
| --- | --- |
| `72844e91805`, the test alone (here `60ebc820dd2`) | both cases fail: rows whose request changed hold the settings of a later step |
| `91040fb8183`, three buffers for the six settings | both cases pass; with six more files of the sampler and verification at `ebca7844673` 482 passed, 4 skipped |
| the same through one class for all settings, `674a5fe3018` here | both cases pass; the same seven files on dgx4, 02:43 UTC: 482 passed, 4 skipped |

**What the test does not cover:** it uses the real buffers and settings, but not the engine's own step, no real drafter and only one rank. That the late
reads happen in an engine, and that no answer changed so far, is read from the code, not measured.

## Cluster shapes

- Acts on: every shape.
- Measured on: one GPU, the test above.
- To test: one engine start on any shape, answers unchanged at temperature 0 and with a seed.

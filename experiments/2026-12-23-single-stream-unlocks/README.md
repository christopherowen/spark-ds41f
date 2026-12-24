# Stop verifying a doomed draft half way through the model

**Status: built and evaluated on `tp4-ring` (`dgx1..dgx4`, `spark-ds41f:exp-candidate-88-performance-r9d` at commit `827c15da728`); negative screen at Step 3 (`over_start: 0.0`, `passed: false`).** Host unit tests (`tests/test_mid_cut.py`, 11/11) and GPU kernel parity tests (`packages/spark_ds41/tests/kernels/test_mid_cut.py`) pass. Stopped cleanly per Step 3 below and left `mid_cut` unconfigured (`None`, zero kernel launches) across all candidate profiles.
Base commit: `6a9c03fa18e` (candidate-88 `r7`), evaluated on consolidated `r9d` (`827c15da728`, including `draft-controls-r2`).

The drafter is not trained or changed.

## Why

One stream on `tp4-ring` decodes at about 91.6 tok/s on `1221` with the stream fix: 25.9 ms a step, 2.44 tokens a step. 100 tok/s needs 2.2 ms less a step, or 2.66 tokens.

Each step verifies about 2.6 drafts and accepts about 1.5. The other 1.2 rows are run through all 40 layers and thrown away. A live row costs about 2.4 ms and a dropped one about 0.4 ms, because the experts skip it, so a doomed row wastes about 2 ms.

The step's cutoff picks its drafts before the forward, from the drafter's confidences alone. Half way through, the target's own state says more. This is item 13 of the one-stream list in `TODO.md`.

## Change

| Commit | Change | Output |
|---|---|---|
| Drop drafts the target already rejects half way through the model | At one layer, a small linear probe scores each kept draft. Rows after the first one that no longer pays are marked as padding, so every later layer's experts skip them. | same |
| Add the test jobs and record of the one-stream unlocks | Profiles, jobs and this file. | none |

"Same" holds for greedy and for seeded sampling. Only the last rows are dropped, no kept row reads them, and the token emitted at a position never depends on whether its draft was kept. The random draw belongs to the token's position, not to the step.

It acts only on one request's decode steps. It stays off for several streams, prompts, structured output, logprobs or `top_p`/`top_k` with sampling, `lite`, and shapes with pipeline stages. Without the `mid_cut` setting nothing is built and no kernel is launched.

The probe is a file of its own, fitted offline from recorded steps. It reads the target's state, the LM head and the drafter's finished confidence. A new checkpoint needs a new file; the engine refuses one fitted on another.

```json
"mid_cut": {"probe": "/cache/mid-cut/probe.safetensors", "sha256": "...", "tau": 0.1}
```

## What to expect

Estimates from recorded step costs, before the probe's own cost:

| Doomed rows caught, half way through | Gain | One stream |
|---|---:|---:|
| Half | +2.3 to +2.8% | 93.7 to 94.1 tok/s |
| All (ceiling) | +5.7% | 96.8 tok/s |

So this does not reach 100 alone. How many rows a probe catches is unknown until step 3 below, which needs no speed run.

## Testing strategy

Each stage must pass before the next. `mid_cut` is also a recipe setting (`scripts/recipe.py`), so the checkout that runs the jobs must contain the first commit.

### 1. Build and test

```sh
python3 -m unittest discover -s tests
```

On a build host, from the published commit:

```sh
bin/spark --cluster-config experiments/2026-12-23-single-stream-unlocks/tp4-dev.json build prepare
bin/spark --cluster-config experiments/2026-12-23-single-stream-unlocks/tp4-dev.json build check
bin/spark --cluster-config experiments/2026-12-23-single-stream-unlocks/tp4-dev.json build image --apply
```

Then the release tests (`docs/release-benchmark.md`). `test_mid_cut.py` checks the kernels against torch.

### 2. Record steps

```sh
python3 scripts/lab.py run --keep-open experiments/2026-12-23-single-stream-unlocks/record-tp4.json
```

192 prompts, one at a time, on topics no timed run uses. The first node writes up to 12,000 steps (about 4 GB) under `cache/mid-cut`, with the states entering layers 12, 16, 19 and 24.

### 3. Fit, and decide

On the first node, engine stopped, CPU only:

```sh
docker run --rm --network none --memory 60g -e CUDA_VISIBLE_DEVICES= \
  -v "$PWD/cache:/cache" -v "$HOME/.cache/huggingface/hub:/hub:ro" \
  -v "$PWD/experiments/2026-12-23-single-stream-unlocks:/s:ro" \
  --entrypoint python3 spark-ds41f:exp-single-stream-unlocks /s/mid_cut_probe.py /cache/mid-cut \
  --checkpoint /hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe \
  --out /cache/mid-cut/probe.safetensors
```

It holds out a quarter of the requests and replays them with each predictor. A better starting cutoff needs no probe, so the probe is credited only with what it adds to the best one.

**Pass:** at least +1% on the held-out requests. It writes the file and prints its `sha256` and `tau`; put both in `tp4-cut-dev.json`.
**Stop:** less than that. The idea is dead at these layers, and nothing else here is worth cluster time. If the `confidence` line alone gains, that is a result for `2026-12-23-draft-controls`.

### 4. Correctness

```sh
python3 scripts/lab.py run --keep-open experiments/2026-12-23-single-stream-unlocks/gate-tp4.json
```

**Pass:** greedy output is identical alone, where the cut acts, and in a batch, where it does not.
**Stop:** any difference.

### 5. Speed

```sh
python3 scripts/lab.py run --keep-open experiments/2026-12-23-single-stream-unlocks/screen-tp4.json
```

Two boots each of the cut and the control, in one session.

- `text_sha256` must be the same in all four arms. If not, stop.
- `verified_per_draft` must fall. If not, the cut is not acting.
- `accepted_per_draft` may fall by the few tokens the fit predicted, no more.
- **Keep** if the 16-prompt sweep is faster on both boots by more than its interval (it resolves 0.5 to 0.9%), and 2 and 4 streams are unchanged.

Then `suites-tp4.json` against `1221`.

### Separately: a fresh one-stream trace

```sh
python3 scripts/lab.py run --keep-open experiments/2026-12-23-single-stream-unlocks/trace-tp4.json
```

It uses the control's image, so it can run first. The last one-stream trace is from candidate-61. `experiments/2026-11-17-c1-floor-now/floor_trace.py` splits it into bandwidth, launches, exchanges and gaps, which is what the next idea should be chosen from.

## Looked at and left out

| Idea | Why |
|---|---|
| Start each layer's expert reads as soon as they are chosen | Saves 1 to 2 µs a layer, 0.15 to 0.3% a step. That is below what a screen resolves, and it changes the hottest kernel. Revisit if the trace shows a larger gap there. |
| Fewer expert launches | Mostly built: two fused launches, or one at exactly two rows. |
| Fill the waits on the network | Built: the L2 prefetch runs there. |
| Send the ring's all-reduce without the host relay | Already written, on `exp/2026-12-23-two-step-sliced-send`. It adds to this one. |
| 512 MiB memory blocks | No code. `doctor` reports it, only a reboot restores it, and the recorded loss is at most 0.6%. |

If the cut works, a verified row costs less, so the starting cutoff should be priced again and may admit more drafts.

## Measured result (`tp4-ring`, `r9d`, 2026-12-24)

1. **Step 2 (`record-tp4` on `dgx1..dgx4`, image `spark-ds41f:exp-candidate-88-performance-r9d`):**
   - Booted `tp4-ring` with `VLLM_DS41_MID_CUT_RECORD=/cache/mid-cut` and `VLLM_DS41_MID_CUT_RECORD_STEPS=12000`.
   - Ran `192` single-stream prompts (`-c 1`, `max_tokens=192`, `temperature=0`); `text_sha256: 79292844f040a2dcbeee0a3975e9985af7b392b8eeed3ed30e5203e7e604337a`.
   - Rank 0 (`dgx1`) recorded the full `12,000` decode steps (`24,306` labelled draft rows across layers `12, 16, 19, 24`).
2. **Step 3 (`mid_cut_probe.py`, engine stopped, CPU only):**
   - Command:
     ```sh
     docker run --rm --network none --memory 60g -e CUDA_VISIBLE_DEVICES= \
       -v "$PWD/cache:/cache" -v "$HOME/.cache/huggingface/hub:/hub:ro" \
       -v "$PWD/experiments/2026-12-23-single-stream-unlocks:/s:ro" \
       --entrypoint python3 spark-ds41f:exp-candidate-88-performance-r9d /s/mid_cut_probe.py /cache/mid-cut \
       --checkpoint /hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe \
       --out /cache/mid-cut/probe.safetensors
     ```
   - With `draft-controls-r2` active, the starting drafter-confidence cutoff already reaches held-out `AUC = 0.8464` (`accepted_per_step = 2.517`, `verified_per_step = 3.025`).
   - Linear probes at layers `12`, `16`, `19`, and `24` reached at most `AUC = 0.8546` (`layer 24`, `+0.0082` AUC), yielding **`over_start = 0.0`** (`0.0%` throughput gain over the best starting cutoff after accounting for half-model row cost) and **`passed: false`**.
3. **Conclusion:**
   - Stopped at Step 3 as specified (`< +1%`), removed temporary `cache/mid-cut` shards on `dgx1..dgx4`, and left `mid_cut` disabled (`None`) in all candidate and serving profiles so zero extra probe parameters are loaded and zero mid-layer kernels launch.

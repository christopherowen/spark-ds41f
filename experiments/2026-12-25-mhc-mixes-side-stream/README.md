# The mHC mixes on the side stream

**Status: qualified and taken (`4a931a407323`, image `spark-ds41f:exp-vllm-0-36-0-r6`, `sha256:b4717ee807dec217b750d4eeb182e525e26dbaa483ee9cb87eab4a799f32ddad`).** Author base commit: `954444a817071604e08779d1ebef0bfce979c495`; cluster qualification base commit: `d9194c17cb6f91f2133e8734dd9c872933dd3429` (`spark-ds41f:exp-vllm-0-36-0-r4`, `sha256:8c28111bbbefb6889a877b96412615e058a4383c94e49fa36003400c9c238427`).

**One variable:** where a decode entry's `fn` projection runs. Today it is inside the fused entry kernel, on the main stream. Here it runs on the Sinkhorn stream (`aux_stream`), just before the Sinkhorn kernel.

## Why

Every sublayer entry of up to 16 rows multiplies the updated streams by `fn` and turns the result into the post-mix, the combination and the next pre-mix. The sublayer that follows reads none of them. Only the next entry does, because of the lag.

The [async Sinkhorn split](../2026-11-21-mhc-async-sinkhorn/README.md) moved the second half of that work off the main stream and won about 1% on `tp3-triangle`. The product stayed. The [fusion survey](../2026-10-25-fusion-survey/README.md) lists it as row 3, "coefficients on a side stream", with a ceiling of 2.0% greedy and 2.6% sampled. No later try is recorded.

## Change

All in `packages/spark_ds41/spark_ds41/tilelang/mhc.py`:

- `project_streams_fused_norm` and its all-reduce variant fold, collapse, norm and cast. They no longer read `fn`.
- `project_streams` has a mode `"mixes"`: today's projection from the written streams, without the collapse. It has no grid barrier, so it cannot wait for blocks that a neighbour keeps out.
- `_mhc_pre` launches it on the side stream before `finalize_sinkhorn`, behind the same events. Every reader of the mixes already joins them.
- What it reads (the streams, `fn`, `scale` and `base`) is held until that join in `_SINKHORN_READS`, so a caller may drop it, in a captured graph too. If the Sinkhorn launch fails, the projection before it is still joined.
- Two branches of `_mhc_pre` that could not run are gone: the fused path always has the side stream.

Larger entries and the chunked prefill kernels do not change. The row count decides, not the phase: a short prefill, or a last chunk of up to 16 rows, takes the new path too. There is no switch: compare two images.

## Outputs

Same bits. The arithmetic and its order are the same, on the BF16 streams the fused kernel used from registers. The old all-reduce variant was built with `_PREFILL_CHUNK_PASS_CONFIGS` and the projection has `_PASS_CONFIGS`: in the generated source that is three more `__syncthreads()` and no other line (`receipts/checks.txt`).

The new tests in `test_deepseek_v41_tilelang_mhc.py` compare the entry with the old path, `project_streams` + `finalize`, and with the chunked prefill kernels, which have a projection of their own. They also cover one captured graph on inputs A, B and A again, the order of launches and events, what is held until the join, a failed launch, and the all-reduce variant as a switched fabric uses it: 1 to 16 rows, all four ranks, eager and replayed. The results are in `receipts/checks.txt`.

## Kernel times

`bundles/decode-entry` is a chain of 80 entries, half before attention-sized GEMMs and half before FFN-sized ones, with a prefetch and a 40 µs wait before each. The entries read rows that are already reduced, as `tp4-ring` does below 48 rows (`DIRECT_ROCE_RING4_MIN_ROWS`). One GB10, 100 replays a cell, each cell on two sets of inputs, one process a run.

Medians in µs a half-layer. Three processes of the base image and two of the candidate, in the order base, base, candidate, candidate, base, all with equal digests:

| Rows | Base | Candidate | Saved, mean | Saved over 80 entries | Of a 25.9 ms step |
|---:|---:|---:|---:|---:|---:|
| 1 | 129.0 to 129.2 | 125.0 to 125.2 | 4.0 | 0.32 ms | 1.2% |
| 2 | 128.9 to 129.1 | 125.2 to 125.4 | 3.7 | 0.30 ms | 1.2% |
| 4 | 129.5 to 129.8 | 125.8 to 126.0 | 3.7 | 0.30 ms | 1.2% |
| 6 | 130.0 to 130.3 | 126.5 to 126.7 | 3.6 | 0.29 ms | 1.1% |
| 8 | 130.8 to 131.2 | 127.2 to 127.5 | 3.5 | 0.28 ms | 1.1% |
| 16 | 134.0 to 134.4 | 131.2 to 131.9 | 2.6 | 0.21 ms | 0.8% |

The last column divides by the step of one stream; a step with more rows is longer. The digests cover the last streams and every entry's mixes, normed rows, E4M3 bytes and scales, not the GEMMs' outputs.

The side stream has the highest priority, as `aux_stream` does. With the main stream one step above it instead, the chain still gained 3.6 µs at 1 row, 2.7 at 4 and 1.4 at 16 (one process each).

The table uses runs 1 to 5 of `receipts/one-gpu.jsonl`, which ran one after another. Run 6 is a later repeat of the candidate, 0.5 to 0.7 µs faster than runs 3 and 4. Runs 7 and 8 have the main stream above the side stream. Runs 9 and 10 are one more candidate and base, with the bench and the package as they are here; they saved 3.4 to 3.8 µs at 1 to 8 rows and 2.6 µs at 16. Five runs before run 1 stopped without a number, on an error in the bench (`receipts/checks.txt`).

**Earlier benches, not in the table** (`receipts/earlier.jsonl`)

- Where buffers lie can move a kernel by a few percent, and both images allocate in a fixed order. The first bench was a prototype with both versions in one process, on the same buffers. With the side stream at the highest priority it saved 4.3 to 4.4 µs at 1, 4 and 6 rows; the base against itself differed by less than 0.1 µs.
- The second bench used the entry fused with the all-reduce on `ring4`, which `tp4-ring` declines at these row counts. Its gain of 4.7 µs does not count. With the main stream above the side stream, that path lost about 12 µs instead; I did not find out why.

Both used the kernels CUDA 13.0 compiles, without the evict-first hint.

**Limits of these numbers**

- An October image: TileLang 0.1.15, with stand-ins for the vLLM and sparknet names it lacks (`receipts/older_image.py`). The kernels ran as CUDA 13.5.79 compiles them, with the evict-first hint. The image's CUDA 13.0 encodes that hint with two registers that nothing writes (`receipts/checks.txt`), so there it is left out.
- The wait is a timer. No network.
- The GEMMs stand for the sublayers. The router, the experts and the attention kernels on `aux_stream` are not in the chain.
- The entry fused with the all-reduce, as switched fabrics use it from one row on, is tested for equal bits and not timed.

## Prediction

0.15 to 0.3 ms a step on `tp4-ring` with one stream: 0.6 to 1.2% of the [25.9 ms](../2026-12-23-single-stream-unlocks/README.md) on `1221`. The chain alone says 0.3 ms for 80 entries. Less in a real step if the projection slows the experts, or delays the compressor and index work that shares `aux_stream`.

## Rule, fixed before the first cluster run

Two boots an arm, control and candidate in the order A B B A, at `tp4-ring`. It passes when:

1. 128 of 128 greedy outputs are identical and `KL = 0` on every boot;
2. the grid's decode geometric mean at 1 to 16 rows is at least 0.5% faster, and both candidate boots beat both control boots;
3. no band of row counts is slower than both controls. Bands above 16 rows should not move.

If a trace shows the projection still running when the next entry could start, or the expert kernels stretched by more than the entry gains, reject it.

## To run

In the current images, with nothing replaced:

```sh
python3 -m unittest discover -s tests
# in the candidate image, one GPU
python -m pytest tests/kernels/test_deepseek_v41_tilelang_mhc.py -p tests.kernels.deepseek_v41_pdl_sources
# the bench: once with the base image and once with the candidate's in candidate.json
B=experiments/2026-12-25-mhc-mixes-side-stream/bundles/decode-entry
scripts/lab.py kernel-local $B --out $B/out/base
scripts/lab.py kernel-local $B --out $B/out/candidate
# the lab checks only the exit status; this must print nothing
diff <(grep -o '"digest.*' $B/out/base/output.txt) <(grep -o '"digest.*' $B/out/candidate/output.txt)
```

I have run the first command only: I do not have those images. What I ran instead, in a container of the older image with no network. `/b` holds `bench.py`, `receipts/older_image.py` and `anygrid.patch` (see there), and `PYTHONPATH` is `packages/spark_ds41` of the base or of this change, then `/b`:

```sh
run='import older_image, bench; bench.main()'
EXPORT=/o python3 -c "$run"                       # writes the kernel sources, compiled by CUDA 13.0
# with CUDA 13.5.79: put the hint back into every source, compile it
sed -i 's/cp\.async\.cg\.shared\.global \[%0\], \[%1\], 16;/cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;/' $X.cu
nvcc --cubin -O3 -lineinfo -arch=sm_121a -std=c++20 -I$TILELANG/src -I$CUTLASS/include -o /b/cubin/$X.cubin $X.cu
SUBST=/b/cubin python3 -c "$run"                                  # runs 1 to 6, 9, 10
SUBST=/b/cubin AUX=default MAIN_PRIORITY=-1 python3 -c "$run"     # runs 7 and 8
SUBST=/b/cubin python3 -m pytest -p older_image --noconftest -k decode_entr \
  tests/kernels/test_deepseek_v41_tilelang_mhc.py -p tests.kernels.deepseek_v41_pdl_sources
```

The older image and the exported sources are not in this repository, so nobody else can repeat these runs exactly. In runs 7 and 8 a wrapper set the priority, `MAIN_PRIORITY` does the same. The bench destroys its graphs since run 9, and the package holds all that the side stream reads.

## Single-GPU and `tp4-ring` cluster qualification (2026-12-26)

### 1. Single-GPU kernel suite and `decode-entry` ABBA (`spark-0013`, CUDA 13.5 / TileLang 0.1.16)

- Linux repository unit suite: `1,342` passed (`2` skipped, `0` failed); full 249-file `release-tests` gate bundle: `14,757` passed (`676` skipped, `0` failed, `0` batch variants, `0` unequal bits).
- `pytest tests/kernels/test_deepseek_v41_tilelang_mhc.py -p tests.kernels.deepseek_v41_pdl_sources` inside `spark-ds41f:exp-vllm-0-36-0-r6` (`sha256:b4717ee807dec217b750d4eeb182e525e26dbaa483ee9cb87eab4a799f32ddad`): `262` passed (`89` kernels launched, `87` with PDL, `0` violations).
- Four separate processes (`A B B A`) of `bundles/decode-entry-base` (`r4`) and `bundles/decode-entry` (`r5` and `r6`) via `scripts/lab.py kernel-local`. All 12 output digests matched byte-for-byte across all runs (`diff` empty; `r6` saved `2.87 µs` at 1 row, `2.76 µs` at 2 rows, `2.67 µs` at 4 rows, `2.62 µs` at 6–8 rows, and `1.91 µs` at 16 rows):

| Rows | `r4` (`a1, a2`) median (µs) | `r5` (`b1, b2`) median (µs) | Saved, mean | Saved over 80 entries |
|---:|---:|---:|---:|---:|
| 1 | 133.25 to 133.50 (133.39) | 130.52 to 130.79 (130.69) | 2.71 µs | 0.217 ms |
| 2 | 133.57 to 133.90 (133.75) | 130.97 to 131.18 (131.09) | 2.66 µs | 0.213 ms |
| 4 | 134.02 to 134.35 (134.20) | 131.46 to 131.78 (131.66) | 2.54 µs | 0.203 ms |
| 6 | 134.80 to 135.16 (134.97) | 132.24 to 132.58 (132.45) | 2.53 µs | 0.202 ms |
| 8 | 135.40 to 135.88 (135.69) | 133.09 to 133.38 (133.24) | 2.45 µs | 0.196 ms |
| 16 | 139.15 to 139.60 (139.39) | 137.48 to 137.84 (137.64) | 1.75 µs | 0.140 ms |

### 2. First `tp4-ring` 4-boot `A B B A` (`r4` vs `r5`, shared `aux_stream`) — missed at 16 rows

Ran `r4-a1`, `r5-b1`, `r5-b2`, `r4-a2` on `dgx1`–`dgx4` (`--empty-kv-cache` on every boot; `sonar model` 256 prompts + `sonar engine` 20 decode shapes × 100 replays, plus full correctness gates on `r5-b1`: dual `sonar_determinism --wide` `0` diffs, `batch_invariance_gate --repeats 10` `1,120/1,120`, `tool_gate` `120/120`, `saved-prompt-end --deep` `0` wrong, `image-prompt-end` `0` wrong):

- Model behaviour: `256/256` greedy outputs identical (`edcd1f66a2b7303ab4ca1431f0e34aaedd6ceda9b5acf835b377f86a49b7dc30`), `KL = 0.000e+00` across `65,536` positions, `perplexity = 1.28049` (`+0.000%`).
- `1..8` rows (7 shapes): `-0.407%` `step_ms_median` (`-0.571%` `step_ms_floor`, `-0.657%` `forward_ms_floor`, `-0.85%` / `-0.94%` at `1x2 @4K`), with both `r5` boots beating both `r4` boots.
- `12..16` rows (3 shapes): `+0.177%` `step_ms_median` (`8x16 @4K`: `15.605, 15.578 ms` -> `15.652, 15.635 ms`, `+0.33%` median / `+0.51%` `forward_ms_floor`, both `r5` boots slower than both `r4` boots). Combined `1..16`-row geometric mean was `-0.232%` median (`-0.370%` floor), missing the `-0.50%` mark and rule 3.
- Cause: `_sinkhorn_stream` shared vLLM's high-priority `aux_stream` (`priority = -5`) with `attention.py`'s decode KV compressor and indexer (`_can_overlap_wqa_gather`), queuing 40 CTAs of `project_streams("mixes")` ahead of the compressor/indexer on `aux_stream` and preempting `main_stream` (`priority = 0`) at 16 rows.

### 3. Dedicated-stream screen (`r5-own1`, `r5-own2`) and final `r6` (`4a931a407323`) verification — passed

1. **Overlay screen (`27fdca48bcb7`, `r5-own1` / `r5-own2`, 2 boots):** Moving `_sinkhorn_stream` unconditionally to a dedicated `least_priority` (`0`) stream improved all 10 `1..16`-row shapes to `-1.880%` `step_ms_median` (`-1.915%` `step_ms_floor`, `-2.287%` `forward_ms_floor`; `8x16 @4K` flipped from `+0.33%` to `-0.42%`), but slowed `16x32 @4K` (`32` rows, where `project_streams` runs on `main_stream` and only the 1-CTA `finalize_sinkhorn` runs async) by `+1.45%` (`20.468, 20.406 ms` -> `20.767, 20.698 ms`) because the 1-CTA `finalize_sinkhorn` at `least_priority` starved behind full-SM 32-row MoE waves.
2. **Final rework (`4a931a407323`, `spark-ds41f:exp-vllm-0-36-0-r6`, `r6-b1` / `r6-b2`, 2 boots):** `_sinkhorn_stream(device, with_mixes=True)` uses a dedicated `least_priority` (`0`) stream for `1..16`-row entries (decoupling the 40-CTA `"mixes"` projection + `finalize_sinkhorn` from `aux_stream`) while `with_mixes=False` (`17..128` rows, 1-CTA `finalize_sinkhorn` only) retains `aux_stream` / `high_priority` (`test_decode_entry_separates_mixes_stream_from_aux_stream` added and passed):
   - **Greedy identity & KL:** `256/256` identical (`edcd1f66a2b7`), `KL = 0.000e+00` across `65,536` positions on both boots.
   - **All 20 grid shapes (`scripts/sonar_table.py`):** **`-0.92% ±0.10%` (`repeat +0.06%`, `margin 0.32%`, verdict `better`, `0` `worse` shapes)**.
   - **`1..16` rows (all 10 shapes):** **`-1.753%` `step_ms_median` (`-1.957%` `step_ms_floor`, `-2.318%` `forward_ms_floor`)**, both `r6` boots (`13.7012, 13.6908 ms`) beating both `r4` boots (`13.9325, 13.9484 ms`):
     - `1x2 @4K`: `13.287 / 13.301` -> `12.960 / 12.951 ms` (`-2.51%`, `better`)
     - `1x3 @4K`: `13.307 / 13.310` -> `12.997 / 12.966 ms` (`-2.45%`, `better`)
     - `1x3 @64K`: `13.572 / 13.683` -> `13.290 / 13.316 ms` (`-2.38%`, `better`)
     - `1x3 @256K`: `13.366 / 13.329` -> `13.027 / 13.022 ms` (`-2.42%`, `better`)
     - `1x3 @1016K`: `13.401 / 13.336` -> `13.051 / 13.071 ms` (`-2.30%`, `better`)
     - `1x6 @4K`: `14.017 / 14.017` -> `13.727 / 13.730 ms` (`-2.06%`, `better`)
     - `4x8 @4K`: `13.968 / 13.976` -> `13.727 / 13.689 ms` (`-1.89%`, `better`)
     - `4x12 @4K`: `14.586 / 14.571` -> `14.352 / 14.394 ms` (`-1.41%`, `better`)
     - `2x12 @4K`: `14.964 / 14.959` -> `14.767 / 14.845 ms` (`-1.04%`)
     - `8x16 @4K`: `15.613 / 15.598` -> `15.522 / 15.503 ms` (`-0.60%`, `better`)
   - **Above 16 rows (all 10 shapes):** every shape `same` in `sonar_table.py` (`16x32 @4K`: `20.554 / 20.489` -> `20.588 / 20.501 ms`, `+0.11%`).
   - **Startup memory floor (`dgx1`–`dgx4`):** `MemAvailable >= 10.01 GiB` head (`dgx1`), `>= 12.30 GiB` workers (`dgx2`–`dgx4`).
   - **Conclusion:** passes all criteria; incorporated into `1226`.

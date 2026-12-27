# The mHC mixes on the side stream

**Status: built, tested and timed on one GPU with an older image. Not run on a cluster.** Base commit: `954444a817`.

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
# the bench: a copy of the bundle, once with the base image and once with the candidate image; set both tags first
B=$(mktemp -d)/decode-entry
cp -R experiments/2026-12-25-mhc-mixes-side-stream/bundles/decode-entry "$B"
image() { python3 -c 'import json, sys; p = sys.argv[1] + "/candidate.json"; c = json.load(open(p)); c["image"] = sys.argv[2]; json.dump(c, open(p, "w"), indent=2)' "$B" "$1"; }
image "$BASE_IMAGE" && scripts/lab.py kernel-local $B --out $B/out/base
image "$CANDIDATE_IMAGE" && scripts/lab.py kernel-local $B --out $B/out/candidate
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

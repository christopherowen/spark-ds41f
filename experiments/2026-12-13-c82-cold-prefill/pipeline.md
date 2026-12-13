# Expert tails, column exchange and sparse attention at CED 2,560

These are isolated trials on the same TP4 ring as [the depth study](lengths.md).
Parent for this round was efcf5246e23f725521d8835d803944fc643b2ac7.
The replay depth, context, batch limits, expert weights, arithmetic, router,
top-k and rank order stayed fixed. No change to a released baseline.

## Isolated GPU tests

Times below are median percentage changes in elapsed time, relative to each
case's own control. Negative is faster. Each case uses ten CUDA event samples
per variant, rotating forward and backward, after the initial launch. These are
within-process timings. The serving comparisons use separate boots. The evidence records every
sample, including unfavorable cases. Peak memory is the maximum allocated by
PyTorch in the test process in MiB, including inputs and controls.

| Run | Change | Faster / cases | Median | Peak MiB |
|---|---|---:|---:|---:|
| mx1 | Last tile sized per expert, gate and down | 0 / 34 | +16.33% | 4813 |
| mxg | Same, CUDA graph replay | 0 / 34 | +15.38% | 4814 |
| bn2 | Short column groups, 96 active experts including masked tail | 9 / 9 | −10.71% | 5756 |
| bn2 | Long column groups, all cases ≥ 8,192 | 0 / 13 | +7.86% | 5756 |
| ov1 | Two raw record tiles in flight | 14 / 18 | −0.30% | 1968 |
| ov1 | Issue two QK products before folding either | 0 / 18 | +44.44% | 1968 |
| ov2 | Second raw buffer, native capacities | 17 / 19 | −0.25% | 2244 |
| ovi | Integrated second buffer, including partial rows | 22 / 27 | −0.26% | 1990 |
| bl1 | Reduce maximum over 16 instead of 32 positions | 8 / 42 | +4.55% | 1210 |
| bl2 | Same at native plan capacities | 2 / 44 | +7.08% | 1255 |

All completed cases had exact outputs on the comparisons in their drivers.
The synthetic inputs test mechanics and cost. Serving tests check model outputs.

### What the checks cover

* [Mixed heights](experts.json) keep each dispatch tile at its original
  address and give it to just one of the eligible height kernels. Allocated
  row slots processed fell by a median 10.17%. Gate-only and down-only
  changes took 6.26% and 9.64% more time in eager mode. Graph replay did
  not recover the extra time. The 96-expert cases represent routing density
  close to that in [the 2,560-row trace](lengths.json). The 384-expert
  cases stress the tail population.
* [Exchange](exchanges.json) measures the full local routed path with
  deterministic copies for the three peers. It cannot measure transport.
  For 1,536–3,072 rows, reduce 128 output columns at a time and send
  each completed group of 1,280 on a second stream. At ≥ 8,192 rows
  project 1,280 columns per call. Both use four transfers. The decoder
  and encoder can hit different ranges in the same request. The 3,987-row
  cases use the unmodified path on both sides. The first attempt (bn1)
  failed in the control on its second case. Its mock wrote the local
  rank's slot on the side stream while the main stream was filling it.
  The real exchange omits that slot. The corrected test (bn2) copies
  peers only, checks zero padding, and compares against a full unsliced
  combine. All 17 eligible short shapes were faster locally.
* [Attention](lookahead.json) already loads the next raw record tile
  while doing matrix products. Two raw buffers allow a second tile to
  load without duplicating the dequantized KV or changing a four-chunk
  fold. Each extra buffer is 36 × 528 = 19,008 bytes per CTA. Drain the
  last copy with wait group zero. The two-chunk loop without the extra
  buffer is a separate control. At 16,192 rows on the integrated kernel,
  131,072 stored records gave 7.98% and 7.32% lower time on 128- and
  256-entry pages. At 262,144 records the reductions were 10.95% and
  7.42%. At 524,288 time increased 0.59% and 0.23%. At 1,048,576
  records, 256-entry pages were 5.91% faster. These counts are records
  in one layer. Each stored record covers one or two prompt tokens.
* [Indexing](shortlist.json) already fuses score generation with
  32-position maxima. The finer reduction halves the final gather span
  and doubles the maxima. The existing generic gather also replaces
  the vectorized 32-position path. Compare the entire plan, including
  selection, with exact visible BF16 scores, ordered positions, forced
  tail blocks, tied rows, candidate IDs and counts. All 22 native source
  cases slowed down. At width 1,048,576 with 256 rows the source
  plan needed 22 MiB more scratch. The native plans use page sizes
  128 and 256 with widths 524,288 and 1,048,576 respectively. Some
  short active extents are controls inside the large plan. The
  separate short index path is unchanged.

### Reproduce the isolated runs

Use the repository's [window rules](../../docs/lab.md), all four
holds and an idle, jointly stopped group. Use a clean, separate DGX4
checkout at the stated commit for each run. Wait for GPU temperature
below 55 °C. These commands are from that checkout. No host dependency
installation, upstream patch or image change was required.

```sh
E=experiments/2026-12-13-c82-cold-prefill
M=packages/spark_ds41/spark_ds41
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
bin/spark doctor
git diff --check e147362dc33..HEAD
python3 -B "$E/mixed.py" --check
run_screen() {
    program=$1
    shift
    overlay=()
    if [ "$program" != mixed ]; then
        overlay=(-v "$PWD/$M:/code/spark_ds41:ro")
    fi
    flock -n /tmp/spark-lab-gpu.lock timeout 550 docker run --rm --gpus all \
        --network none --shm-size=1g -v "$PWD/$E:/trial:ro" "${overlay[@]}" \
        --entrypoint sh "$image" -ec '
        export PYTHONPATH="/code:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
        export SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge+bands+longbands
        python3 -B -u "$@"' screen "/trial/$program.py" "$@"
}
# b0b10cbcd760f0c099e8a7cf568e6ac6729fa7f3
run_screen mixed            # mx1
run_screen bandtrial        # bn1, failed control
run_screen overlap          # ov1
run_screen blocks           # bl1
run_screen mixed graph      # mxg
# aafc03c0dd1ab6ba06fcd003146532b43b93a762
run_screen bandtrial        # bn2
run_screen overlap native   # ov2
run_screen blocks native    # bl2
# 9a760d2e4400957d80eeb67e1fec934645e0eb25
run_screen overlap native   # ovi
# From the evidence commit
python3 -B "$E/check_pipeline.py"
```

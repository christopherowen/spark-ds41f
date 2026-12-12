# Where the non-finite hidden state behind the CORRUPTED quarantine starts

## Question

Issue #1388: the sampler's quarantine (`quarantine_corrupt_requests`) flags a request as
`SinkOutcome.CORRUPTED` with value 2147483647 at output positions between 236 and 8526, a few
times in a day of serving, on 1209 and candidate-81 at tp4-ring, tp4-switched and tp8. On 1209 the
flag also crashes the API server (a str in `grammar_compile_error_reqs`; fixed on candidate-82 by
`3463700407d`). The value is the kernel's ceiling: a sampled row's hidden state held NaN or Inf,
or one of its residual-stream sink columns was non-finite or at least 2^31. Which layer, on which
rank, produces it first?

Known so far:

- The mhc_post PDL race (`2065858af94`, candidate-82) reads stale rows only for GLP-steered
  requests. One reporter's events were all on the steered name, but our own 1209 event (RIPAL
  `cap16-r-2`, `experiments/2026-12-10-ripal-copy-drafts`) was on the plain name at C=1 with 77K to
  104K of context.
- The copy-draft divergence (`473ae68a30d`, candidate-82 r12) made the TP ranks verify different
  drafts above 32K of context. The paired 1209 traces below connect that divergence to the
  first non-finite KV read.

## Variable

None: an observation of candidate-82 r12 at tp4-ring exactly as `candidate-82/tp4.json`, with a
debug hook that records where activations first go non-finite.

- `tp4-c82-r12-nanwatch.json`: r12 with the watch (`SPARK_NANWATCH=1`).
- `tp4-c82-r12-nanwatch-inject.json`: the same with an injection armed on rank 1 at layer 21, to
  prove the watch end to end. Its boot is not used for the hunt.
- `tp4-1209-nanwatch-deep.json`: the 1209 arm with `SPARK_NANWATCH_DEEP=1`: four more checkpoints
  inside each watched attention layer (below), and host `query_start_loc_np` in the step ring.
- `tp4-1209-nanwatch.json`: spark-ds41f-1209 as released (`config/cluster.json`, tp4-ring) with the
  watch writing every 32 steps, for a hunt on the release our own event came from. On 1209 a
  quarantine takes the API server down (the plain string in `grammar_compile_error_reqs`), and
  the workers would stop before writing the event, so the arm also sets
  `SPARK_NANWATCH_CONTAIN=1`: the hook stores the quarantine's error as `RequestError`, as
  candidate-82's `3463700407d` does. That changes what happens after a quarantine, not the
  arithmetic before it. `nanwatch/contain_check.py` runs the quarantine on one corrupted request
  in the 1209 image (CPU) and sends its error through the engine-to-API-server decoder: switch
  off, the error is a `str` and the decode fails (`ValidationError: Expected object | null, got
  str`), the crash; switch on, a `RequestError` that decodes.

## The watch

`nanwatch/spark_nanwatch.py`, mounted with a `.pth` loader into the container's site-packages.
The target model runs without torch.compile and the FULL decode graphs record its Python forward,
so every hook is capture-safe (fixed-shape torch ops on buffers allocated in the profiling run, no
synchronization, no branch on a device value) and the graphs check every replay.

- Per target layer (draft layers skipped), each row's max-abs value at five checkpoints: the
  residual streams mHC pre hands the attention sublayer (`pre_res`, the layer's input), the
  attention output, the MoE input, the MoE output and the residual the layer returns; plus the
  embedding and the model output. Not the attention's BF16 input: in the layers without a
  compressor or indexer mHC pre runs with `write_bf16=False` and writes only the MXFP8 copy the
  projections read, so that tensor is never written (the first injection boot read values near
  the BF16 maximum and NaN there from the engine's warmup on, with every output clean). A row's
  max-abs is NaN or Inf when any of its values is.
- Steps whose rows reach the layers in place are checked: decode and prefill below the CED
  boundary's 2048 tokens. Sequence-parallel prefill and the CED-gathered layers are skipped
  (counted as `skipped`).
- After each forward, one reduction masks padding rows and keeps, per checkpoint, the first step
  and row with a non-finite value, the number of such steps, the largest finite value, and the
  first step whose finite max-abs exceeds `SPARK_NANWATCH_BIG`.
- `GPUModelRunner.prepare_attn` numbers the steps, keeps the last 4096 steps' requests, and every
  256 steps synchronizes once and writes new events, with their steps' requests, to
  `{checkout}/cache/nanwatch/rank<r>.jsonl` on each node, plus a periodic `beat` with the per-layer
  maxima and the forward count (which proves the hooks run in graph replays).

Reading an event: the earliest slot at the first step on the earliest rank is where the value
starts. `L<n>.attn_out` with a clean `L<n>.pre_res` is attention; `L<n>.ffn_in` or
`L<n>.out_res` with a clean `attn_out` is mHC post_pre or its attention-side mixes (or GLP
steering, which acts between them); `L<n>.ffn_out` with a clean `ffn_in` is the MoE;
`L<n+1>.pre_res` with a clean `L<n>.ffn_out` and `out_res` is mHC pre or the FFN-side mixes; a
value that appears on one rank and reaches the others one collective later names the rank.

`nanwatch/smoke_nanwatch.py` checks the hook on one GPU with stand-in classes under a captured
CUDA graph: a NaN in a padding row is ignored and an injected NaN is found at its layer and step.

Deep mode (`SPARK_NANWATCH_DEEP=1`) adds four checkpoints between `pre_res` and `attn_out`, in
computation order: `q_lat` and `kv_lat`, the latents the fused front returns (`_front`: q
normalized, kv normalized and rotated, before the SWA record is written); `q`, as the attention
core (`forward_mqa`) receives it; and `core`, the core's output before `o_proj`. `forward_mqa`
joins its side streams before the core writes on the main stream, so reading its output after
the call is ordered. A step's first slot is the earliest in that order, so `kv_lat` first would
mean the projection or the norm, `core` first with clean latents the core (its selection or the
cache it reads), and `attn_out` first with a clean `core` the output projection or its
reduction. `q` and `core` are each rank's own heads, so the ranks that flag them first are the
ones whose heads went non-finite; the latents may be gathered and read alike on every rank.

## Commands

Inside lab window `dgx1-1796975535` (opened 2026-12-11 07:52 UTC), driven by hand: the nodes
detached at this experiment's commit with `cluster sync --apply`, each arm booted with
`bin/spark --cluster-config <arm> cluster start --replace --apply`, a heartbeat loop refreshing the
hold. The watch files are root-owned (the container writes them), so they are removed through a
container (`docker run --rm --entrypoint rm -v .../cache:/cache <image> -rf /cache/nanwatch`).

```sh
# smoke test, one GPU on dgx1
docker run --rm --gpus all --entrypoint sh -v ~/spark-lab/nan-origin:/nw \
  -e SPARK_NANWATCH=1 -e SPARK_NANWATCH_INJECT_LAYER=2 -e SPARK_NANWATCH_EVERY=4 \
  spark-ds41f:candidate-82-r12 -c 'cd /tmp && python3 -I /nw/smoke_nanwatch.py /nw/smoke-out'
# injection: a 30,000-token greedy request, then the inject file on rank 1's node
docker exec spark-ds41f touch /cache/nanwatch/inject     # on dgx2
```

```sh
# cache-mode smoke test, one GPU
docker run --rm --gpus all --entrypoint sh -v <checkout>/experiments/2026-12-11-nan-origin/nanwatch:/nw:ro \
  -v /tmp/c/smoke:/out -e SPARK_NANWATCH=1 -e SPARK_NANWATCH_EVERY=4 -e SPARK_NANWATCH_CACHE=1 \
  -e SPARK_NANWATCH_INJECT_LAYER=99 spark-ds41f:1209 -c 'cd /tmp && python3 -I /nw/smoke_cache.py /out/cache'
# prefill GEMM repeat test, one GPU per node (TileLang cache: a copy of the node's)
docker run --rm --gpus all --entrypoint sh -v <checkout>/experiments/2026-12-11-nan-origin:/exp:ro \
  -v /tmp/c/gemm:/g -e TILELANG_CACHE_DIR=/g/tilelang -e XDG_CACHE_HOME=/g/xdg -e CUDA_CACHE_PATH=/g/nv \
  spark-ds41f:1209 -c 'cd /tmp && python3 -I /exp/gemmrace/gemm_repeat.py /g/out.json [--repeats 3000 --rows 1000,4096 --noise]'
```

The hunt runs RIPAL (realmark `bf2ea3a`, `hunt/ripal_arm.py`,
its default C=1/2/4 schedule at the recipe's temperature, plain model name) in a loop on the watch
arm, and after each run copies every node's watch file and counts the engine's quarantine lines.
The initial hunt had a six-hour cap. `drive3.sh` uses four hours and per-arm run limits.
On normal exit the driver restores production from `origin/main` and closes the window.

## Runs

### Smoke test

Passed at `ab4b9154250`: under CUDA graph replay a NaN in padding rows is not reported, the
injected NaN is reported at `L2.attn_out` row 0 at its step with every later checkpoint at the same
step, and the device forward counter counts the replays (5 when step 4 began: the eager call, the
capture's warmup call and three replays), so the recorded graph runs the checks. On the engine the
counter reads 266 at step 256 on every rank: the profiling and warmup forwards plus one a step.

The first version also checked the attention's BF16 input. On the first injection boot (`1ca96307926`)
that slot read values near the BF16 maximum and NaN from the engine's warmup requests on, in the
layers without a compressor or indexer only (`write_bf16=False`, above), with every output clean.
It was replaced by `pre_res`.

### Injection (`tp4-c82-r12-nanwatch-inject.json`, `ab4b9154250`)

Booted in 74 s. A 600-token warmup request, then a 30,000-token greedy request; rank 1 found the
inject file at its step 228 (one request, 32 rows: a verify step with 31 drafts) and set row 0 of
layer 21's attention output to NaN.

| Rank | First slot at step 228 | Slots flagged |
|---|---|---|
| 1 (dgx2, injected) | `L21.attn_out`, row 0 | 95 |
| 0, 2, 3 | `L21.ffn_out`, row 0 (one collective later) | 92 |

The sampler's quarantine fired in the same step: `Sink: request ..., next output position 1798:
numerical corruption (NaN/Inf or runaway residual 2.14748e+09 at row 0)`, the reports' value. The
request ended with `numerical_corruption` and the engine went on serving: a 1,200-token request
right after completed. No slot was flagged before step 228 and no finite value passed 1e7. The
largest finite values per layer in this boot's first 256 steps: the returned residual grows from 1.3
at layer 0 to 3.2e5 by layer 39; attention outputs stay below 75, MoE outputs below 2.2e4.

### Hunt (`tp4-c82-r12-nanwatch.json`, `ab4b9154250`)

Booted at 08:03 UTC (92 s). A RIPAL run takes about 8.5 minutes (56K generated tokens, C=1 up to
104K of context a lane). The watch's cost, from `hunt-1` against `r12-1` and `r12-2`
(`experiments/2026-12-11-copy-path-band`, the same arm without it): decode 90.5 t/s at C=1
against 96.2 and 98.5 (about 7% slower), 135.7 at C=2 against 144.0 and 146.5 (6%), 212.9 at
C=4 against 212.2 and 215.8 (none visible). Its beats show one checked forward a step and no
slot flagged.

Fourteen runs, 08:03 to 09:54 UTC (`hunt-1` to `hunt-14`), 184,576 decode steps on every rank:
no non-finite value and no finite max-abs above 1e7 in any checked slot on any rank, and no
quarantine in the engine log. RIPAL flagged 34 submissions in those runs (0, 1, 3, 3, 5, 4, 3,
3, 0, 1, 5, 0, 2 and 4): word corruption without a numerical event. `hunt-15` was stopped 40 s in
to move the window to the 1209 hunt (`drive.sh` killed without its restore, so the window stayed
open). For scale: 1209 and its copy-cap variants quarantined once in about nine RIPAL runs
(`experiments/2026-12-10-ripal-copy-drafts`, `cap16-r-2`); at that rate 14 clean runs happen by
chance about one time in five, so r12 is not yet shown free of it.

### Hunt on 1209 (`tp4-1209-nanwatch.json`, `9f552ad1f1c`)

The same window and loop (`drive2.sh dgx1-1796975535 4 <arm> hunt-1209`), cap four hours.
Booted at 09:58 UTC (97 s). The container's log shows the four model hooks and the quarantine
containment loaded, and every rank writes a beat every 32 steps.

`hunt-1` to `hunt-4`: no event (RIPAL flags 1, 3, 1, 2). `hunt-5` (flags 2): one quarantine,
10:38:26 UTC, at the C=4 level: `Sink: request chatcmpl-ac91f1db…, next output position 60:
numerical corruption (NaN/Inf or runaway residual 2.14748e+09 at row 4)`. With the containment
the engine kept serving and `hunt-6` started on time.

The watch, identical on all four ranks:

| | |
| --- | --- |
| step | 65875: 24 rows, four requests at 81,651 to 82,524 tokens of context (scheduled 6, 6, 6, 17: upper bounds, since 1209 verifies adaptively; the ring did not record the row split) |
| first non-finite | `L20.attn_out`, row 8, on every rank; `L20.pre_res` finite |
| then | every later checkpoint of the same step and row through `L39.out_res`, and `final` (row 7) |
| steps | two in the interval with a non-finite `L20.attn_out` |

Reading:

- `attn_out` is the attention layer's output after its own cross-rank reduction: in the
  injection, the NaN put into rank 1's `attn_out` reached the other ranks only at `ffn_out`, so
  nothing between `attn_out` and the MoE combines ranks. A NaN from any one rank's heads reaches
  every rank's `attn_out`, so this checkpoint cannot name the rank. The deep checkpoints `q` and
  `core` hold each rank's own heads before `o_proj`, and can.
- Layer 20 is special in the 1017 checkpoint's `text_config`: the first layer at compress ratio 1
  (2 for layers 2 to 19), the last KV source (`kv_source_layer_ids` [2, 8, 14, 20]: layers 20 to
  39 read its cache), an index source, and the candidate source (`candidate_source_layer_id` 20,
  `candidate_topk_blocks` 2048).
- The quarantined request's row 4 is the watch's row 8, so its rows start at 8 - 4 = 4. Rows 0 to 7
  (the earlier requests and this request's first four rows) stayed finite; row 4 and the rows
  after it, which attend to row 4's position, did not. That fits a NaN in row 4's own kv, or in what
  row 4 alone selected from the cache.
- A 24-row step runs on the decode GEMM tiles (`DECODE_ROWS` 64), which 1209 already ran without
  warp specialization, so the prefill tiles' scale-staging race candidate-82 fixed (`847d4b4d56f`)
  is not this step's projection; KV written earlier by a prefill is not ruled out.

To locate it inside the attention layer, the hunt moved to `tp4-1209-nanwatch-deep.json` (below).

`hunt-6` (flags 2) finished on the shallow arm after its driver was stopped at 10:45 UTC to
switch arms (killed without its restore, so the window stayed open): no further event. On 1209,
one quarantine in six runs; on r12, none in fourteen.

### Hunt on 1209, deep (`tp4-1209-nanwatch-deep.json`, `f00cd26241f`)

The engine stopped with `cluster stop --apply` for the smoke test on dgx1's GPU in the 1209 image,
in both modes: shallow, the injection first at `L2.attn_out`; deep, the stand-in's NaN kv latent
first at `L2.kv_lat`, then `L2.core` and `L2.attn_out`, with `L2.q_lat` and `L2.q` clean and the
padding NaN ignored, under CUDA-graph replay. Booted at 10:49 UTC (85 s), cap three hours: every
rank loads the front-and-core wrapper, none disabled, and its beats carry nine checkpoints a layer
(layer 20 at step 32: `pre_res` 14,208, `q_lat` 7.7, `kv_lat` 4.9, `q` 17.3, `core` 4.5,
`attn_out` 4.2, `ffn_in` 19.4, `ffn_out` 17,792, `out_res` 14,208).

`hunt-1` to `hunt-23` (10:51 to 13:54 UTC): no watch event and no quarantine, 305,184 decode steps
on every rank, none skipped. RIPAL flags 3, 4, 1, 0, 3, 7, 1, 1, 1, 2, 2, 1, 2, 4, 4, 3, 1, 4, 4, 2,
3, 0, 3 (56 in 23 runs, 2.4 a run, as on r12: 34 in 14). The cap ended the hunt; the driver
restored production (main sync, boot 73.6 s, `doctor --live` OK) and closed the window at
13:56:56 UTC.

On 1209 that makes two quarantines in 38 runs (one in about nine earlier, one in six shallow,
none in 23 deep), about 5% a run. At that rate 23 clean runs happen by chance about one time in
three, and r12's 14 about one time in two: neither the deep arm's silence nor r12's says anything
yet, and at about 2.7 hours a decode event the hunt is too slow to localize further.

### Code read: layer 20's attention in 1209

Read from the 1209 container's `spark_ds41` and compared with the `candidate-82-r12` image's.

- **1209 and r12 run the same attention code.** `model/attention.py` differs only by the loop
  LoRA hooks, inactive in serving. Whatever r12 changed that bears on this lies outside the
  attention module: the prefill GEMM tiles (`847d4b4d56f`), the mHC post's PDL wait
  (`2065858af94`, after attention, so not the origin of a NaN first seen at `attn_out`), the copy
  drafts (`473ae68a30d`) and the scale tails.
- **No read before a PDL wait races in the attention path.** A scan of every 1209 TileLang kernel
  for global loads before `pdl.chain()`/`wait()` finds, on this path, the compressor (step
  metadata, slot maps), the MXFP4 index-key writer (positions, slots) and sparse MLA (positions,
  cos/sin, sinks). All read metadata the step's builder wrote before the forward, or weights;
  none is written by the kernel launched just before. The one hazardous case, the mHC post's
  residual and mixes, is the one r12 fixed.
- **The overlapped decode path orders its streams.** At layer 20 (compressor and indexer) the
  index query runs on the aux stream while the compressor finishes on the main stream; the
  deferred q RoPE and the shared decode metadata run on aux once main has waited for it; main
  waits again before attention. No missing wait found. With 24 rows the indexer splits rows
  across ranks (`rows >= 24`) and all-gathers the selections before attention reads them.
- **The probes cannot see cache writes.** A NaN first in `core`, with `q` and the latents finite,
  can come from a cache entry written earlier and read only when a decode row's top-k selects
  it. That fits the event: one row of one request, rows 0 to 7 finite, again on the next step,
  first at layer 20, the KV source of layers 20 to 39 and the first at ratio 1. It also fits the
  rarity. Sequence-parallel prefill takes `_sp_front`, not `_front`, so the deep `q_lat` and
  `kv_lat` cover decode only, and no checkpoint reads what the compressor or the front writes to
  the caches.
- **1209's prefill GEMM tiles are one candidate writer.** Every block-32 FP8 projection above 64
  rows runs `mxfp8_gemm`'s prefill tiles, which in 1209 staged scales with cp.async onto TMA
  mbarriers (fixed in r12 by `847d4b4d56f`). A wrong or unwritten scale byte (UE8M0 0xFF is NaN)
  gives a wrong or NaN row. Of the writers into layer 20's caches only the fused Q-A/KV
  projection (1792 x 5120, the SWA records) is block-32 FP8; the compressor's projection
  (`SPLIT_BF16`) and the index keys' `wk` (`project_bf16_partials`) are BF16 GEMMs. A bad SWA
  record from a prefill would reach every row within 128 positions, including the earlier rows
  of the request that stayed finite, so this path does not fit the event as well as a selected
  compressed entry does.

Next: a cache-write watch (every writer into the caches, at every forward, prefill included),
which catches a bad write whether or not a decode row ever reads it, and a repeat-and-compare
test of 1209's prefill `mxfp8_gemm` at the deployment's projection shapes.

### Prefill GEMM repeat test (`gemmrace/gemm_repeat.py`, `75eac701b20`)

Lab window `dgx1-1796998171` (opened 14:09 UTC), engine stopped on all four nodes
(`cluster stop --apply`), one container per node in the 1209 image with a copy of the node's
TileLang cache. At each TP4 prefill shape of the block-32 FP8 projections (fused Q-A/KV
1792 x 5120, Q-B 8192 x 1280, indexer Q-B 4096 x 1280, WO-B 5120 x 2048 and 5120 x 1024, shared
gate/up 1152 x 5120, DSpark context KV 512 x 5120 split-K, DSpark main projection 1280 x 15360),
the kernel as 1209 serves it runs back to back against a reference: the same `_mxfp8_gemm`
compiled in the same image with `TL_ENABLE_ASYNC_COPY=False`, as candidate-82 builds it. The
generated CUDA differs as intended: the served build stages its scale words with
`tl::cp_async_gs` onto the TMA mbarriers (2 per kernel), the reference with plain stores (0);
both compile cold in under 2 s, so neither came from the other's cache entry.

| pass | runs per shape and row count | rows | side stream | nodes | served runs | differing | non-finite |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| 1 | 300 | 65, 1000, 4096 | none | dgx1-4 | 28,800 | 0 | 0 |
| 2 | 3,000 | 1000, 4096 | 512 MiB `mul_` per GEMM | dgx1, dgx3 | 96,000 | 0 | 0 |
| 2 | 3,000 | 1000, 4096 | none | dgx2, dgx4 | 96,000 | 0 | 0 |

The reference repeated bit-identically too. In isolation, and with a competing memory stream,
1209's prefill GEMM gave the reference's bits on every one of 220,800 runs: the race candidate-82
removed did not show at these shapes. It is not ruled out under serving's own concurrency (PDL
chains, the aux stream, collectives), but nothing here points at it.

### Hunt on 1209 with the cache-write watch (`tp4-1209-nanwatch-cache.json`, `75eac701b20`)

The smoke tests passed first on dgx1's GPU in the 1209 image: shallow (`L2.attn_out` first),
deep (`L2.kv_lat` first) and `smoke_cache.py` (padding ignored under graph replay; a NaN only in
layer 3's compressor latent found at `L3.c_lat` and `L3.ikey` row 1 in the injected step; a
sequence-parallel rank's rows reported by global row: `L1.proj` row 10, `L0.c_val`, `L0.c_lat`
and `L0.ikey` row 12).

Same driver (`drive2.sh dgx1-1796998171 4 <arm> hunt-1209-cache`), cap four hours. Booted at
14:20 UTC (85 s). Every rank loads the front, compressor and index-key checks, none disabled.
The first beat (step 4,128) shows cache checks at all 40 target layers with nothing skipped:
`proj` at every layer, `c_val` and `c_lat` at the compressor layers, `ikey` at the index
sources (layer 20: `proj` 1.9, `c_val` 4.8, `c_lat` 7.2, `ikey` 2.4).

`hunt-1` to `hunt-23` (14:20 to 17:33 UTC), RIPAL flags 0, 5, 3, 1, 7, 0, 2, 4, 4, 3, 1, 2, 6, 2,
1, 4, 4, 1, 0, 2, 1, 3, 1 (57 in 23 runs). `hunt-6` exited 2 with the suite incomplete: one
response failure at C=2 and one at C=4, where four of 16 tasks finished; no watch event or
quarantine, not investigated further. No quarantine in any run. One watch event, in `hunt-14`
(16:09 to 16:17 UTC), identical on all four ranks (`events.py`):

| | |
| --- | --- |
| step | 181,972: 54 rows, three C=4 requests (scheduled upper bounds 6, 17, 32, host query starts 0, 18, 36, 54), 77,550, 77,609 and 77,610 tokens computed |
| row | 52: the third request's draft at zero-based offset 29 or 30 (the first two requests together occupy 22 or 23 rows) |
| first non-finite | `L20.core` on ranks 1 and 2 (dgx2, dgx3); on ranks 0 and 3 `L20.attn_out`, after the reduction |
| finite at layer 20 | `pre_res`, `q_lat`, `kv_lat` and `q` on every rank |
| cache writes | every write into the caches of layers 0 to 20 finite for the whole run; the row's `proj` at layers 21 to 39 non-finite, downstream of the NaN |
| then | every later checkpoint of the row through `final` |
| outcome | no quarantine: the request (C=4 lane 2, task 2, request 5) finished normally with a `read_file` call, so the row's token was not kept; neither of the run's two flags is on that task |

The driver was stopped with `stop-hunt` during `hunt-24` at 17:39 UTC: the arm could localize no
further. It restored production (main sync, boot 139.8 s, `doctor --live` OK) and closed the
window at 17:43:41 UTC.

Reading, with the 1209 source (`spark_ds41`, the image's vLLM):

- **The bytes differ by rank.** Every rank writes the same records, the cache buffer starts
  zeroed (`_allocate_kv_cache_buffer`), and new blocks are not re-zeroed
  (`uses_only_written_slots`), so a slot inside the cache holds zeros or an older finite record,
  the same on every rank. Keys and values are the same latent, so a non-finite element in any
  attended record would reach every head on every rank. Ranks 0 and 3 stayed finite: ranks 1
  and 2 read bytes that ranks 0 and 3 did not.
- **The top-k cannot leave the written page columns.** At layer 20 (compress ratio 1, 256-entry
  pages) the index-key and main caches share one per-row visible length, `(position + 1) /
  ratio` (`builder_kernel`). The decode metadata writes every page column below it; the top-k
  selects below it, `-1` padded, and the candidate count covers only positions below the
  extent (`_final_writer`). Even a stale score past the extent stays in the last written
  column. Correct indices reach only in-cache slots, the same on every rank.
- **Two kernels, one layer.** The 54-row step ran the sparse MLA kernel's extend schedule (the
  decode schedule covers up to 28 rows: 16 heads a rank, 5 segments, 48 SMs); `hunt-5`'s
  quarantined 24-row step ran the decode schedule. That points at how the inputs become ready
  rather than at either kernel's code.
- **PDL holds within the stream.** Every PDL kernel on the path (front, compressor, index-key
  writer, scorer, top-k, RoPE, decode metadata, sparse MLA) waits at top level, so no CTA skips
  it, and TileLang sets the launch attribute only on kernels that contain the wait
  (`has_cuda_pdl_sync`). The reads before a wait are weights, slot maps, positions, block
  tables and the RoPE table, which the step's builders write before the forward.
- **Not yet checked:** the joins into the main stream of the aux stream (index query,
  compressor, deferred q RoPE, decode metadata) and the side stream (the top-k all-gather), and
  whether the next step's builders can overwrite the positions, slots and lengths this step
  still reads.

Next: at layer 20, check the attention output after the kernel and, on a non-finite row,
re-run the same kernel at once on the settled inputs, recording the row's top-k, page-table row
and slots on every rank. Finite on the re-run: an input was not ready when the kernel read it (a
race). Non-finite again: bad bytes, which the record names.

### Poison hunt on 1209 (`tp4-1209-nanwatch-poison.json`)

In place of the re-run check: poison, which raises the event rate as well as separating the two
explanations. Under CUDA graphs the attention core's inputs sit at fixed graph-pool addresses, so a
read before their producer writes them mostly sees the previous step's values for the same row,
finite and plausible, and passes unseen; only rarely are the leftover bytes garbage that becomes
a NaN. Poisoned, every such read becomes a NaN.

The arm is the cache-write hunt's (`tp4-1209-nanwatch-cache.json`) with three settings:

- `VLLM_KV_CACHE_POISON=1`, vLLM's own debug switch: every newly allocated block of every
  attention cache (SWA, main, index keys, compressor state) is filled with 0xFFFFFFFF through
  1209's TileLang `fill_kv_blocks` (`runner/step_kernels.py`), instead of keeping a freed
  block's old records. Every record format reads that as non-finite: FP8 0xFF is NaN, and the
  index keys' FP4 nibbles carry an FP8 scale of 0xFF. A read of a slot its request has not
  written becomes a NaN. This tests the cache spec's own claim (`uses_only_written_slots`: no
  V4.1 kernel uses a slot its block's owner has not written).
- `SPARK_NANWATCH_POISON=1`, in the watch hook (`nanwatch/spark_nanwatch.py`, poison mode):
  - before every step, block 0 is filled the same way (`kv_block_zeroer.zero_block_ids([0])`).
    Block 0 is the block pool's null block, never allocated to a request, and the metadata
    kernels map it to -1, so no correct read reaches it;
  - `_write_decode_metadata`, before the metadata kernel writes them on its own stream: SWA
    slots 0 (the null block), window and top-k lengths at their full widths, and the main page
    table 0 (the kernel writes only a row's live columns, so every other column then holds the
    null block, not stale pages);
  - `_index_chunk`'s top-k output, before the selection writes it, and the receive buffer of
    the eager asynchronous top-k gather (`SPRows._launch_pynccl_gather` with one added line,
    before the gather's ready event): `1 << 30`, a position no row reaches. The sparse MLA
    clamps its page to the page table's last column (4,095), which no row shorter than about
    1M tokens writes, so it resolves to the null block;
  - `Partial` and `PartialStats`, the decode schedule's scratch, at layer 20: NaN.

  Each fill runs on its producer's stream just before the producer, never between producer
  and consumer, so it adds no barrier inside a producer-consumer pair. Not poisoned: q (the
  projection allocates it), the positions and slot maps the step's builders write, and the
  synchronous all-gather's receive buffer (vLLM allocates it; the graphs use this path).
- `TILELANG_CACHE_DIR=/cache/spark-ds41f/jit-poison/tilelang`, a copy of each node's TileLang
  cache, because the poison fill kernel is not in production's.

This needs no kernel change: the poison values route a bad read to the null block through
each kernel's own lookup, so the check sits in the data the kernels already read. It does
not name the buffer. The layer where the NaN starts narrows it (decode metadata is built at
layers 0, 2 and 20; top-k at the index sources 2, 8, 14, 20, 24, 28, 32 and 36), and with the
event rate raised, an arm with one poison off settles it quickly.

Reading the outcome:

- NaN events far more often than one in two to three hours: something reads before the write
  or reads entries never written. Splitting the poisons (KV poison off, or the buffer fills
  off) names which.
- Events every step from the first requests, on every rank alike: a kernel that loads and
  then masks unwritten entries (0 × NaN), an artefact of poison, not the fault. Each is
  either masked and the hunt rerun, or is itself a read past the written entries worth fixing.
- No change in the rate: neither reading early nor reading unwritten cache, for the buffers
  poisoned here. What remains is q, the step builders' buffers, and arithmetic.

The import check passed in the 1209 image without a GPU (CUDA platform forced, device
capability stubbed): every poison patch applies (the gather's source edit, the metadata,
top-k and scratch wrappers, the per-step null-block fill) beside the watch's own wrappers.

```sh
# TileLang cache copy, each node (the container owns the cache files)
docker run --rm --network none --entrypoint sh -v ~/projects/spark-ds41f/cache:/cache spark-ds41f:1209 \
  -c 'mkdir -p /cache/spark-ds41f/jit-poison && cp -a /cache/spark-ds41f/jit/tilelang /cache/spark-ds41f/jit-poison/'
# inside the window, on dgx1, at this experiment's commit
bin/spark --cluster-config experiments/2026-12-11-nan-origin/tp4-1209-nanwatch-poison.json cluster sync --apply
./drive2.sh <window> 4 experiments/2026-12-11-nan-origin/tp4-1209-nanwatch-poison.json hunt-1209-poison
```

Window `dgx1-1797032918` (opened 2026-12-11 23:48 UTC), nodes detached at `571a348d1a3`, booted
23:49 to 23:51 UTC (149 s; `fill_kv_blocks` compiled once into the arm's cache). Every rank's
container carries the three settings and logs every poison piece in action (`null-block`,
`decode-metadata`, `page-table`, `topk`, `topk-gather`, `decode-scratch`), none disabled; the
watch's start records carry the poison settings. No traceback.

| run | RIPAL flags | new watch events | quarantines |
| --- | --- | --- | --- |
| `hunt-1` | 1 | 0 | 0 |
| `hunt-2` | 2 | 3 | 2 |
| `hunt-3` | 2 | 0 | 0 |
| `hunt-4` | 0 | 2 | 0 |

Five events in four runs (40 minutes), against one in 23 runs (three hours) on the same arm
without poison. No flood: no event in the first run, none at short context, none identical
on every rank. Every event is a C=4 decode step at 72K to 80K tokens of context, and starts
at layer 2 or layer 20, in the core on one or two ranks:

| step | rows | row (request row) | first non-finite | ranks with `core` first |
| --- | --- | --- | --- | --- |
| 24,518 | 24 | 22 (4th request, row 4 of 6) | `L2.core` | 0, 2 |
| 25,739 | 75 | 42 (3rd request, offset 30 or 31) | `L20.core` | 0 |
| 26,156 | 35 | 10 (2nd request, row 4 of 6) | `L2.core` | 3 |
| 48,587 | 36 | 34 (2nd request, offset 28 to 30) | `L20.core` | 0, 1 |
| 53,160 | 46 | 44 (4th request, offset 26 to 30) | `L20.core` | 1 |

Both quarantines are event rows that were kept (steps 24,518 and 26,156); the other three
were draft rows the verification discarded. Layer 2's caches were written finite every time
(the cache-write watch first flags `L3.proj`, downstream).

Layers 2 and 20 are the first layer of the ratio-2 and ratio-1 cache groups. In decode they
build their group's decode metadata on the aux stream (`_launch_pending_decode_aux`, with the
deferred q RoPE), and layers 3 to 19 and 21 to 39 reuse it from the forward context. Layers 8
and 14 also select a top-k on the aux-stream path but reuse layer 2's metadata, and had no
event. With the two layer-20 events of the unpoisoned hunts, all seven events start at a
metadata-building layer.

### Split arms (`drive3.sh`, `88402e1699e`)

Three arms back to back in window `dgx1-1797035548` (opened 2026-12-12 00:32 UTC), each up to
four RIPAL runs or two runs with events:

- `tp4-1209-nanwatch-poison-nooverlap.json`: full poison with `SPARK_NANWATCH_NO_OVERLAP=1`
  (`_can_overlap_decode` returns False), so the index query, q RoPE and decode metadata run
  in order on the main stream. Tests the aux-stream path.
- `tp4-1209-nanwatch-poison-buffers.json`: `SPARK_NANWATCH_POISON_FRESH=0`, the buffer fills and
  the null block only; new blocks keep a freed block's records, as in production.
- `tp4-1209-nanwatch-poison-kv.json`: vLLM's `VLLM_KV_CACHE_POISON=1` alone.

```sh
./drive3.sh <window> hunt-1209-split \
  experiments/2026-12-11-nan-origin/tp4-1209-nanwatch-poison-nooverlap.json:4:2 \
  experiments/2026-12-11-nan-origin/tp4-1209-nanwatch-poison-buffers.json:4:2 \
  experiments/2026-12-11-nan-origin/tp4-1209-nanwatch-poison-kv.json:4:2
```

The no-overlap arm booted at 00:34 UTC; every rank logged `decode aux-stream overlap off` with
the other poison pieces. Four events in two runs (RIPAL flags 3 and 1), one quarantine:

| step | rows | row (request row) | first non-finite | ranks with `core` first |
| --- | --- | --- | --- | --- |
| 835 | 32 | 30 (1 request, row 30 of 32) | `L20.core` | 1 |
| 14,656 | 25 | 17 (1 request of 32 scheduled, row 17) | `L20.core` | 1 |
| 25,310 | 51 | 43 (3rd request, offset 20 to 24) | `L2.core` | 1 |
| 25,731 | 63 | 36 (2nd or 3rd request, split unknown) | `L20.core` | 0 |

The failures persisted with the aux stream disabled. The even rows of the first arm were
chance (rows 17 and 43 here).

What the events share. Every step is a decode step with drafts (`copy_drafts_max_drafts` 31:
32 rows are one verified token and 31 copy drafts) of at least 24 rows: 24 to 75 in these
nine, 24 and 54 in the unpoisoned hunts. At 24 rows a decode step splits its top-k selection
across the TP ranks (`DeepseekV4Attention._decode_index_split`): rank r selects rows
`[r*L, (r+1)*L)` of the step's `L = ceil(rows/4)` padded rows, and the selected positions are
all-gathered into every rank's `topk_indices_buffer`. In all ten events with a `core` record
(the nine above and run 14 of the cache hunt), the ranks whose core went non-finite first are
not the rank that selected the event row:

| step | rows | L | event row | selecting rank | `core` first on |
| --- | --- | --- | --- | --- | --- |
| 24,518 | 24 | 6 | 22 | 3 | 0, 2 |
| 25,739 | 78 (75) | 20 | 42 | 2 | 0 |
| 26,156 | 35 | 9 | 10 | 1 | 3 |
| 48,587 | 36 | 9 | 34 | 3 | 0, 1 |
| 53,160 | 46 | 12 | 44 | 3 | 1 |
| 835 | 32 | 8 | 30 | 3 | 1 |
| 14,656 | 25 | 7 | 17 | 2 | 1 |
| 25,310 | 51 | 13 | 43 | 3 | 1 |
| 25,731 | 63 | 16 | 36 | 2 | 0 |
| run 14 (cache hunt) | 54 | 14 | 52 | 3 | 1, 2 |

Six of the seven single-rank starts were opposite the selector on the ring
(rank difference two modulo four). These are retrospective patterns. The watch measured
the core output, never the received indices. The rank pattern alone cannot establish
a bad relay. Every captured split step (CUDA graphs reach 218 rows) gathers synchronously:
`SPRows.gather` calls `tensor_model_parallel_all_gather`, and `CudaCommunicator.all_gather`
sends a shard within its dispatch limit (here 6 to 20 rows of 2 KiB) through the RoCE
communicator, SparkNet's one-shot all-gather (`SparknetOneShotAllReduce.all_gather`), not
NCCL. Not yet explained: every index layer (2, 8, 14, 20, 24, 28, 32, 36) gathers its own
top-k, but the events start only at layers 2 and 20. The metadata is built locally on each rank. Its contents at the point of use were not recorded.

A correction to the first arm's reading: `_can_overlap_decode` is given the sequence-parallel
prefill rows, None in decode, so decode steps of 24 to 64 rows do overlap and run the split
(and its query) on the aux stream. The no-overlap arm still split, on the main stream.

Two more arms, one variable each against the no-overlap arm:

- `tp4-1209-nanwatch-poison-nosplit.json` (`cbd0ace9d59`): `SPARK_NANWATCH_NO_SPLIT=1`,
  `_decode_index_split` returns None in decode, so every rank selects every row and nothing is
  gathered.
- `tp4-1209-nanwatch-poison-ncclgather.json` (`68e9c01564a`): `SPARK_NANWATCH_TOPK_NCCL=1`,
  the split stays but its top-k gather goes through the TP group's PyNCCL communicator (receive
  buffer filled with the poison position first).

Both import-checked in the 1209 image (the patched methods resolve to the hook's wrappers).
The window moved to them without a restore: `switch-arms.sh` stopped drive3 with SIGKILL
(its EXIT trap is the restore) during the no-overlap arm's second run, let that run finish,
flushed and collected it as `finish_arm` does, synced the nodes and started a new drive3 with
the no-split arm (up to six runs), then the buffer and KV arms. `switch3.sh` replaced
`switch2.sh`. It would have tried the PyNCCL comparison first, followed by PyNCCL gather,
if the first five runs had been clean. It exited without switching at 01:31:10 UTC.
Neither gather arm ran.

### No split and separate poison sources

Window `dgx1-1797035548` continued on `cbd0ace9d59`. The driver invoked by the switch was

```sh
EXP=experiments/2026-12-11-nan-origin
./drive3.sh dgx1-1797035548 hunt-1209-split2 \
  "$EXP/tp4-1209-nanwatch-poison-nosplit.json:6:2" \
  "$EXP/tp4-1209-nanwatch-poison-buffers.json:4:2" \
  "$EXP/tp4-1209-nanwatch-poison-kv.json:4:2"
```

The runner in `hunt/ripal_arm.py` matches the DGX copy byte for byte. For each arm use
`python3 analysis/events.py <arm-directory>` on its collected logs. The copy in
`~/spark-lab/nan-origin` omits cache-write slots and host query starts. The driver
counts JSON records across ranks. A dump saves the first hit per slot in 32 steps,
so several ranks can report the same step and several bad steps can share one dump.

**Row attribution correction.** In 1209, `model_runner.py` constructs
`query_start_loc_np` from an evenly divided budget. Adaptive verification reallocates
on the GPU only. The recorded host starts are placeholders and the scheduled counts
are upper bounds. The row ranges above use those bounds and total live rows. For example,
at step 181,972 a split of 18/18/18 would exceed the first request's six scheduled rows.
Use the padded graph size for the selector calculation, independent of request boundaries.

**No split.** Boot 00:53:25 to 00:54:50 UTC. All four engine logs confirm both overlap
and splitting disabled. Four complete runs through 01:30:58, flags 1, 1, 6, 2.
Runs 1 and 2 had word flags at C=2 and C=1 respectively with no watch hits.
Runs 3 and 4 reached the stopping rule. Sixteen rank records cover four distinct
reported steps and three quarantined requests.

| Run | Step | Live rows | Event row | First core | Ranks | Quarantine output position |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 3 | 27,839 | 32 | 0 | L20 | 3 | 447 |
| 3 | 27,840 | 32 | 0 | L20 | 3 | same request |
| 3 | 30,876 | 7 | 0 | L0 | 1, 2, 3 | 240 |
| 4 | 51,106 | 9 | 6 | L20 | 1, 2 | 116 |

The first cache-write hit in each report is the next layer's projection.
At step 30,876 there is one request with 91,514 tokens computed. Layer 0 uses
sliding-window attention without indexed top-k. This rules out the split gather as
a necessary cause even without relying on the hook switch.

The cumulative `final` counter is six on each rank through step 53,792. Two
non-finite steps therefore have no separate first-hit record. The ranks agree on
the reported step IDs. The counters alone cannot identify the missing rows.

**Buffers and null block.** Boot 01:31:13 to 01:32:40 UTC. All ranks logged the
metadata, top-k, page table, scratch and null-block fills and confirmed fresh blocks
were left unpoisoned. Four complete runs through 02:09:49, flags 0, 2, 1, 2.
Eight rank records, two reported steps, two hits at `final` per rank and no quarantine.

**KV alone.** Boot 02:10:03 to 02:11:39 UTC. The profile sets
`VLLM_KV_CACHE_POISON=1` and every watch start records the extra buffer poison
as disabled. Two complete runs through 02:29:43, flags 1, 2. Both runs had
events. The 32 rank records contain nine distinct reported steps because steps
24,395 and 24,400 share a dump. Each rank counted eleven non-finite steps at
`final` through step 27,168. The only quarantined request occurs in both of
those steps (output position 38). Its first failing step cannot be identified
from the quarantine line alone.

| Arm | Run | Step | Live / padded | Row | Selector | First core | Ranks |
| --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| Buffers | 2 | 25,723 | 80 / 80 | 46 | 2 | L20 | 0, 1, 3 |
| Buffers | 4 | 46,883 | 32 / 32 | 30 | 3 | L20 | 0, 1 |
| KV | 1 | 7,960 | 34 / 34 | 33 | 3 | L20 | 2 |
| KV | 1 | 12,182 | 68 / 72 | 35 | 1 | L20 | 2 |
| KV | 1 | 12,586 | 56 / 56 | 55 | 3 | L20 | 2 |
| KV | 2 | 21,465 | 49 / 49 | 48 | 3 | L20 | 0, 2 |
| KV | 2 | 21,479 | 48 / 48 | 47 | 3 | L20 | 1, 2 |
| KV | 2 | 24,395 | 84 / 84 | 83 | 3 | L20 | 0 |
| KV | 2 | 24,400 | 24 / 24 | 22 | 3 | L2 | 0 |
| KV | 2 | 26,524 | 54 / 54 | 52 | 3 | L20 | 1 |
| KV | 2 | 26,532 | 44 / 44 | 43 | 3 | L20 | 0, 1, 2 |

In these reports the first affected cache checkpoint for each step was the
following layer's projection. Eight of nine KV rows are the last or penultimate
live row of the batch. Six KV steps have one first-failing rank. Only one of
those six is opposite the selector, compared with six of seven earlier.
Together that makes seven of thirteen. The selector itself is absent from
the first core failures in all 21 split-step reports with core data.

All three boots had steady memory guards active at 3 GiB on all nodes.
No guard trip was reported. These were single diagnostic boots with a stopping
rule, without peak memory measurements or repeat boots for performance comparisons.
The driver restored production from main (`55e1e3c9`), sync exit 0, window
closed 02:32:24 UTC. A separate `bin/spark --cluster-config config/cluster.json doctor --live`
confirmed all four nodes matched, with a weight fragmentation recommendation on
dgx2 and dgx3. The hold was gone and `/v1/models` listed both production endpoints.

### Tracing the bad read

Window `dgx1-1797043832` began at 02:50:32 UTC on the qualified TP4
ring. Diagnostic source was published on `feat/nan-origin-trace` and synced
at `c33262766f7` for the first boot and `3a253e6c976` for the history boot.
The deployment image remained `spark-ds41f:1209`. The initial trace profile
adds device-side copies of the actual request starts, input IDs, positions,
padding bits, selected indices, mapped cache slots and scale bytes from
layers 0, 2 and 20. The history profile also records the chosen copy source,
proposed drafts, committed token counts and returned tokens for every rank. Each
trace keeps a bounded 32-step ring and writes it with a watch event. The
private logs are under `results/private/nan-origin/trace-1209/` on dgx1.

The first 1209 replay ran `c4-1` and `c4-2` using the pinned RIPAL runner,
then a rebuilt 79,532-token request from its saved telemetry. The first
history replay used the same request and temperature 1.0, four concurrent
copies, 16 rounds. It produced 9 malformed `read_file` paths in 64 replies.
The history analyzer found 36 rank disagreements in copy-source choice,
26 in committed count, 69 in input position, and 12 distinct non-finite
steps. Two requests were quarantined. The first complete chain in that
boot is below.

| Step | First rank difference | Consequence |
| ---: | --- | --- |
| 33 | Copy source 7,940 on one rank and 77,459 on three | Different proposed continuations |
| 34 | Committed token count 16 on one rank and 17 on three | The next request position differs by one |
| 35 | The rank behind reads a selected index at its future position | Its corresponding KV scale is poison and `L20.core` becomes non-finite |

At another failing step, all four ranks had identical selected indices and
mapped them to the same physical cache slot. The rank behind held the
0xFF poison scale there, while ranks at the next position held finite
records. The split gather had delivered the same index to every rank.
The missing write is explained by the earlier rank-local committed count.
Layer 2 showed the same one-token overrun at its compression ratio of two.
The old no-split arm also failed, including at layer 0. The evidence now
locates the first divergence before indexed attention.

The controlled fix arm mounts only `tilelang_copy.py` from candidate-82 r12
commit `473ae68a30d` over the 1209 image. Its deterministic atomic maximum
cascade keeps the most recent four positions in each hash bucket. The
container's mounted source hash differed from the 1209 source. On the
same 64-reply replay, all 64 paths were valid. The complete fixed boot covered 29,496 recorded steps, 59,676 request steps
and 1,815 copy-offered requests. It found zero rank disagreements in copy
choice, proposals, input tokens, committed counts or positions. Every rank
reported zero watch events through step 29,728, and the engine log had zero
quarantines. The same 1209 image with the old copy index had twelve recorded
non-finite steps and two quarantines in the matched 64-reply replay.
Earlier candidate-82 r12 work also found zero rank input checksum
mismatches across 7,711 steps.

Commands run from the published checkout on dgx1 after opening the window,
checking the planned shape and synchronizing all four nodes follow. The
second profile changes only the mounted copy-index source. The raw
per-rank JSON and full engine logs remain private.

```sh
EXP=experiments/2026-12-11-nan-origin
bin/spark --cluster-config "$EXP/tp4-1209-nanwatch-trace.json" cluster start --replace --apply
python3 "$EXP/hunt/ripal_arm.py" http://127.0.0.1:8000 \
  --ripal "$HOME/spark-lab/inputs/realmark-bf2ea3a/ripal.py" \
  --out-dir results/private/nan-origin/trace-1209/a --label c4-1 --lanes 4
python3 -I experiments/2026-12-11-copy-path-band/rebuild.py \
  results/private/nan-origin/hunt-1209-split2/tp4-1209-nanwatch-poison-kv/hunt-1.json \
  c=4 1 79532 results/private/nan-origin/trace-1209/79532.json
python3 -I experiments/2026-12-11-copy-path-band/replay.py \
  results/private/nan-origin/trace-1209/79532.json \
  --rounds 16 --copies 4 --temperature 1 --label rep2
bin/spark --cluster-config "$EXP/tp4-1209-nanwatch-trace-fixed.json" cluster start --replace --apply
python3 -I experiments/2026-12-11-copy-path-band/replay.py \
  results/private/nan-origin/trace-1209/79532.json \
  --rounds 16 --copies 4 --temperature 1 --label rep3
python3 "$EXP/analysis/reads.py" results/private/nan-origin/trace-1209/a2
python3 "$EXP/analysis/progress.py" results/private/nan-origin/trace-1209/a2
```

A C4 RIPAL run on the fixed boot reported one word-overlap flag. Two full
C1/C2/C4 RIPAL runs reported two and one. They had no watch events,
quarantines or rank disagreements. The earlier candidate-82 r12 record also
contains occasional word-overlap flags with no mangled paths. These flags
are separate semantic outcomes. RIPAL marks one when the submitted text has
less than 70% word overlap with the expected text. They do not establish
numerical corruption, and these results do not explain their cause.

The first isolated CPU test failed when an import check used Python's `-I`
flag, which removed the image's `PYTHONPATH`. Running the check without
`-I` passed. A first container launch also used a file mount below a
read-only directory and failed before Python started. Both mistakes were
corrected before cluster deployment. The trace round trip, history round
trip and import check then passed on DGX with the 1209 image.

### Paired replay without split or overlap

To check whether the split gather or decode overlap caused the earlier rank
divergence, both arms disabled them and kept the combined poison diagnostic.
The only source difference was the mounted copy index. Both boots used the
1209 image, the same TP4 ring and the same rebuilt 79,532-token request,
replayed for 16 rounds with four concurrent copies at temperature 1.0.

| Arm | Copy index | Valid paths | Rank disagreements in copy choice / committed count / next position | Non-finite events |
| --- | --- | ---: | ---: | ---: |
| `c` | 1209 original | 50/64 | 68 / 50 / 139 | 0 |
| `d` | candidate-82 r12 | 64/64 | 0 / 0 / 0 | 0 |

The old index first selected copy source 7,940 on some ranks and 77,459 on
others at step 33. At step 34 the ranks committed 16 versus 17 tokens. At
step 35 their next positions differed by one. This reproduces the first
three links of the chain without either gather optimization. Both arms had
192 copy-offered request steps in the recorded history. The fixed arm had
no rank disagreement across 924 request steps, zero quarantines and no
non-finite watch events. All four fixed containers mounted the same
`tilelang_copy.py` with SHA-256
`c8a75c40e63f186a879b7448345df90e6334e8ded05a297cb5f979a318270541`.
The original 1209 file had SHA-256
`cb71ca58eea4799852998f907ffc2ad7d2ed1881de277fd9ff4c6b4cc78cdfe3`.

```sh
EXP=experiments/2026-12-11-nan-origin
bin/spark --cluster-config "$EXP/tp4-1209-nanwatch-trace-nosplit.json" cluster start --replace --apply
python3 -I experiments/2026-12-11-copy-path-band/replay.py \
  results/private/nan-origin/trace-1209/79532.json \
  --rounds 16 --copies 4 --temperature 1 --label rep4
bin/spark --cluster-config "$EXP/tp4-1209-nanwatch-trace-nosplit-fixed.json" cluster start --replace --apply
python3 -I experiments/2026-12-11-copy-path-band/replay.py \
  results/private/nan-origin/trace-1209/79532.json \
  --rounds 16 --copies 4 --temperature 1 --label rep5
python3 "$EXP/analysis/progress.py" results/private/nan-origin/trace-1209/d --require-clean
```

## Conclusion

The first rank divergence is the 1209 copy index. Concurrent insertion into
its four-way hash bucket could leave different copy sources on different TP
ranks. Those ranks proposed different drafts, committed different token
counts and advanced to different positions. In the split trace a lagging rank
then read a cache slot whose scale still held the 0xFF diagnostic poison, and
`L20.core` became non-finite. The ranks had received identical selected
indices and mapped them to the same physical slot. The no-split trace
reproduced the draft and position divergence with the old index, while the
candidate-82 r12 index eliminated that divergence under the matched replay.

The deterministic copy-index fix was already in candidate-82 at
`473ae68a30d`; the lasting addition from this investigation is the causal
trace and paired regression record. The RIPAL word-overlap flags observed on
otherwise clean fixed runs remain a separate unresolved semantic symptom.

The diagnostic window closed at 03:41:35 UTC on 2026-12-12. Its restoration
booted `config/cluster.json` on all four nodes and `doctor --live` passed.
The hold was removed, and `/v1/models` listed both production endpoints.

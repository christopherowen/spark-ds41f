# Mangled copied paths under speculation: TP ranks verifying different copy drafts

## Question

RealMark RIPAL on tp4-ring (`experiments/2026-12-10-ripal-c4-verification`,
`experiments/2026-12-10-ripal-copy-drafts`) mangles the `read_file` path the model copies
from the previous `search_records` result, about one call in nine at four streams, and
only with speculative decoding: `file</-3.jsonl`, `file--3.jsonl`, `filefile-5.jsonl`,
`file<|im_start|>File-4.jsonl`, a path cut at `file`. No-spec runs mangled none of 64.
It happens at temperature 0 too, so verification commits the target's own wrong token:
the target's prediction right after `file` is broken on speculative steps.

One request carries it in nearly every speculative run: C=4 lane 3, task 2, a
77,550-token prompt. 19 of 21 speculative runs mangled it (temperature 0 included); all
four no-spec runs, including temperature 0 on the identical prompt, wrote it correctly.

[#1252](https://github.com/christopherowen/spark-ds41f/issues/1252) reported the same
class of damage on 1120 tp4-ring and tracked it to `VLLM_DS41_L2_PREFETCH_WO_BANDS=17-32=10`
with an on/off A/B; it was closed after a clean rebuild, and its prepared A/B
(`experiments/2026-11-21-prefetch-band-long-copy`, not committed) never ran. The band is
still set on tp4-ring in 1126, 1209 and candidate-82. It applies to forwards of 17 to 32
rows: copy-draft steps reach it at one stream, DSpark steps at four (4 x 6 rows), no-spec
steps never.

The experiment started as that one variable. When unsetting the band changed nothing, each
later arm changed one other setting of the same base on the same request, then debug arms
recorded what the engine computed, until the cause was found and fixed (candidate-82 r12).

## Base and variables

- Base: candidate-82 r11 (`7d9233a6782`, image `spark-ds41f:candidate-82-r11`,
  `candidate-82/tp4.json`, copy drafts at 31). `tp4-c82-base.json` pins it.
- Each `tp4-c82-*.json` arm changes one setting of the base (its notes say which); the
  debug arms add a hook module mounted into the image's `dist-packages` through a `.pth`
  file, switched on by an environment variable, and change nothing else.
- The fix: candidate-82 r12 (`473ae68a30d`, image `spark-ds41f:candidate-82-r12`), one
  change to `copy_index` (below); `tp4-c82-r12.json` is `candidate-82/tp4.json` at r12.

## Workload

`rebuild.py` rebuilds the request body from the RIPAL telemetry of
`ripal-c4-verification/no-spec-t0.json` (every request's message count checked against the
recorded `context_messages`); `replay.py` sends it at temperature 0, streamed, alone and as
four concurrent copies, and prints each `read_file` path. A reply is `BAD` when its path is
not the one RIPAL issued or it runs on past the call.

```sh
python3 -I rebuild.py results/private/realmark/ripal-c4-verification/no-spec-t0.json c=4 3 77550 /tmp/c/knife-77550.json
python3 -I replay.py /tmp/c/knife-77550.json --rounds 3 --copies 1 --label c1
python3 -I replay.py /tmp/c/knife-77550.json --rounds 5 --copies 4 --label c4
```

Each arm boots tp4-ring from the experiment commit and sends 23 replies (3 alone, 20 as four
copies), inside lab window `dgx1-1796939447`:

```sh
cd ~/projects/spark-ds41f && git checkout --detach COMMIT
bin/spark --cluster-config experiments/2026-12-11-copy-path-band/ARM.json cluster sync --apply
bin/spark --cluster-config experiments/2026-12-11-copy-path-band/ARM.json cluster start --replace --apply
python3 -I replay.py /tmp/c/knife-77550.json --rounds 3 --copies 1 --label ARM-c1
python3 -I replay.py /tmp/c/knife-77550.json --rounds 5 --copies 4 --label ARM-c4
```

RIPAL on r12 runs as `experiments/2026-12-10-ripal-c4-verification` ran it (realmark
`bf2ea3a`, its `ripal_arm.py`), and `pathbad.py` counts the `read_file` paths that are not
`/workspace/session-N/file-M.jsonl`.

## Runs

Every run, in order (2026-12-10 23:3x to 2026-12-11), 23 replies each:

| Arm | Change from the base | ok | bad |
|---|---|---|---|
| `tp4-c82-noband` | WO row band unset | 10 | 13 |
| `tp4-c82-nosink` | sink rejection off (`VLLM_SINK_REJECTION=0`) | 15 | 8 |
| `tp4-c82-copy5` | copy drafts at 5 (no request verifies more than 6 rows) | 23 | 0 |
| `tp4-c82-nodeadrows` | dead-row cut off | 10 | 13 |
| `tp4-c82-piecewise` | `set.cudagraph_mode` PIECEWISE: not applied (below), so a repeat of the base | 12 | 11 |
| `tp4-c82-copy8` | copy drafts at 8 | 15 | 8 |
| `tp4-c82-copy16` | copy drafts at 16 | 12 | 11 |
| `tp4-c82-noadaptive` | adaptive verification off | refused at start, twice | |
| `tp4-c82-copy6` | copy drafts at 6 (up to 7 rows) | 13 | 10 |
| `tp4-c82-copy7` | copy drafts at 7 | 19 | 4 |
| `tp4-c82-base` | none | 13 | 10 |
| `tp4-c82-nosink` | repeat | 14 | 9 |
| `tp4-c82-engramdelay` | every Engram disk read 20 ms late | 14 | 9 |
| `tp4-c82-stepdump` | step dump (rank 0) | 10 | 13 |
| `tp4-c82-syncgather` | rank-split decode index gather synchronous | 16 | 7 |
| `tp4-c82-nosplit` | decode index rank split off | 13 | 10 |
| `tp4-c82-copy5-piecewise` | not applied, so a repeat of copy 5 | 23 | 0 |
| `tp4-c82-layerdump` | layer dump, first version, FULL graphs (no record of a wide step) | 16 | 7 |
| `tp4-c82-layerdump` | second version, FULL graphs (no record of a wide step) | 9 | 14 |
| `tp4-c82-layerdump` | the hook synchronized inside a FULL capture: start failed (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`) | | |
| `tp4-c82-piecewise2` | PIECEWISE graphs through `--compilation-config` | 11 | 12 |
| `tp4-c82-copy5-piecewise2` | PIECEWISE graphs at copy drafts 5 | 23 | 0 |
| `tp4-c82-layerdump` | on `piecewise2`, layer outputs | 7 | 16 |
| `tp4-c82-layerdump` | + layer 0 and 1 SWA record checksums | 14 | 9 |
| `tp4-c82-layerdump` | + layer 0 record bytes and live input ids | 12 | 11 |
| `tp4-c82-layerdump` | + record check at `_cache_context_kv` (never called under PIECEWISE: the fused front writes) | 13 | 10 |
| `tp4-c82-layerdump` | + record check at `forward_mqa` with the writer kernel (cache frozen: hook disabled itself) | 12 | 11 |
| `tp4-c82-layerdump` | + record check decoded in torch | 15 | 8 |
| `tp4-c82-layerdump` | + every rank's step ids | 9 | 14 |

`tp4-c82-noadaptive` is refused by design: `copy_drafts_max_drafts` requires DSpark adaptive
verification (failed-start logs in `runs/failed-starts/`). `set.cudagraph_mode` in an arm is
rendered into `--compilation-config` from the shape before the arm's `set` merges, so it does
nothing (`docker inspect` showed the base's `--compilation-config`); the `*-piecewise2` arms set
the flag through `serve_options` instead (inspected: PIECEWISE).

What the debug arms showed, on the 32-row copy steps at positions 77579 and 77583:

1. Step dump (rank 0): good and bad requests verify the same rows: ids, positions,
   contiguous slots, logits indices.
2. Layer dump: the good requests are bit-identical through all 40 layers; a bad one with the
   same ids already differs at layer 0's attention, from row 2 on.
3. Layer 0 is sliding-window only. Its records for a few in-step rows hold different bytes
   in the bad request, some written from a near-zero vector (every scale at the 1e-4 floor).
   Each record decodes to the kv row the layer computed (relative error at most 3.3%, FP8
   rounding), and none changes during attention: the kv rows themselves differ.
4. The rows whose kv is zero are exactly the rows whose token is outside rank 0's vocabulary
   shard (57739, 34756, 46148, 60515 are rank 1's; 128825, 128803 rank 3's), a different peer
   from request to request, though the ids are the same: a peer's embedding of that row
   was missing or another token's.
5. Every rank's step ids: in each such step two ranks verified one copy continuation and
   two another (from row 2, `3625, 57739, 15, 21, 23074, 78, ...` against
   `82511, 15, 20, 23074, 78, 1718, ...`), in either pairing.

## Cause

Copy drafts are proposed on every TP rank from its own copy of the request's history. Above
32K tokens `copy_match` looks earlier positions up in a per-slot 8-gram hash index
(`sampling/tilelang_copy.py`). `copy_index` placed an 8-gram in its 4-way bucket by
compare-and-swap into the first stale way and, with every way taken, by `atomic_max` into
the position's home way, so which positions a bucket kept depended on the order its threads
ran. RIPAL's history repeats the same path prefix many times, so its 8-grams overflow their
buckets; each rank's index kept different positions, `copy_match` chose a different source
on each, and the ranks verified different tokens in the same rows. Every rank embeds its
own input ids into the vocabulary-parallel embedding, whose all-reduce then summed
different tokens: a peer's row came back zero or as another token, and the target's
prediction broke for every rank alike.

Only copy drafts beyond DSpark's five reach past six rows, which is why every arm that let
a request verify more than six rows was damaged and copy drafts at 5 were clean (46 of 46
replies; the record does not show whether those copies diverged without effect or never
won over DSpark at these steps). The WO row band, sink rejection, the dead-row cut, graph
mode, the decode index split and Engram timing were each ruled out by their arm.

## Fix

`copy_index` now inserts through an `atomicMax` cascade down the bucket's four ways: a way
keeps the larger of its entry and the carry and passes the smaller on. A bucket ends with its
four largest entries in descending order whatever the order of insertion, and the current
generation outranks every stale entry, so it holds the latest positions, and every rank builds
the same index. `test_copy_index_does_not_depend_on_insertion_order` indexes a history with
about 190 repeats of eight aligned 8-grams, in one pass and in several, against that
reference: it fails on r11's kernel (all three cases) and passes on r12's; the whole
`test_copy_drafts.py` passes (51) on r12's package.

Pending: r12 replays and RIPAL.

## Conclusion

Pending.

# External site receipt: `spark-ds41f-1209` on `tp3-switched`

A second-fleet receipt for `spark-ds41f-1209`, measured the day it was released
on four DGX Spark (GB10) nodes behind a RoCE switch, serving
`DeepSeek-V4.1-Flash-1017` with native weights. Upgraded from
`spark-ds41f-1126` in a single window and A/B'd against it **on the same day,
same client, same prompts**, so the two sides share their conditions.

Same pattern as the earlier receipt in `experiments/2026-11-27-site-tp3-tp4-1126-1017/`.
Node names are generalised (`node1`..`node4`, head `192.0.2.1`); nothing here
carries a real address.

## Setup

| | |
|---|---|
| nodes | 4x DGX Spark (GB10), aarch64; `tp3-switched` uses node1 (rank 0, head) + node2 + node3, node4 free |
| fabric | switched RoCE, CX7 port 1 per node into one switch, two rails, MTU 9000, GID 3, transport `oneshot-switched` |
| shape | `tp3-switched` as shipped: 16 sequences, 6,144 batched tokens, `--long-prefill-token-threshold 6048`, 4.91 GiB KV, context 1,048,576, `--max-parallel-prefills 1`, block size 256, DSpark k=5 |
| site deltas | `--limit-mm-per-prompt {"image":64}`, `SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=0` (Errno 38 on these hosts), `scripts/memguard.sh` patched to warn instead of kill (local policy) |
| weights | local per node, `NFS_SHARE` sourced from node1 |
| image | built from the tag on node4 in 1110 s, copied to the other three; identical id and RootFS layer digest on all four |

`build prepare` reproduced the release's expected trees exactly - vllm
`patch_head ebbddec2` / tree `84401625`, nccl tree `bae6b6ad`, tilelang tree
`272ad5ca`, sparknet tree `c30a397d` - so this is 1209 and not something
adjacent. `doctor` reports `configuration OK` with two expected drifts (the
carve-out and the image limit above). **`tp3-switched` being qualified in 1209
is new for us**: on 1126 the switched shapes kept their 1120 references and we
qualified ours ourselves.

## Headline: the gain is at concurrency, not at a single stream

`v41bench`, 8 categories, thinking off, temperature 0, same prompt set on both
sides, driven from a node that is not the head.

| | 1126 | 1209 | delta |
|---|---:|---:|---:|
| C8 aggregate tok/s | 301.46 | **320.40** | **+6.3%** |
| C8 mean TTFT | 0.511 s | **0.385 s** | **-25%** |
| C16 aggregate tok/s | 438.67 | **455.79** | **+3.9%** |
| C16 mean TTFT | 0.695 s | **0.545 s** | **-22%** |
| C4 aggregate tok/s | 203.13 | 205.33 | +1.1% |
| C1 aggregate tok/s | 88.61 | 88.30 | -0.3% |

Per-category at load: counting ceiling **+10.7%** at C8 and **+13.4%** at C16,
prose +6.7% at C8, math +6.8% at C8, coding +12.8% at C4.

## Three things in the release notes that did not reproduce on this shape

Stated as measurements on `tp3-switched`, not as corrections to the
`tp3-triangle` figures - different shape, different fabric, different probes.

**1. Single stream is flat to slightly slower.** `c1 +0.25%` is claimed; we
measure `-0.3%` aggregate, and an idle-decode probe (200 tokens after an idle
gap, 5 runs) gives tok/s after first token of `-1.9 / -1.9 / -3.5 / +1.2 /
-2.1%` - four of five negative.

**2. Prefill is flat, with mixed sign at every size.** `+1.8..2.7%` is claimed
for source-text prefill. Cold bench rows at 2,950 / 11,592 / 46,810 / 93,335
tokens: `-10.8 / +3.3 / -4.0 / +0.2%`. A salted sweep (unique prefix per
prompt, two passes that agree) at ~3.5K / ~13.5K / ~54.5K / ~109K:
`+7.4 / -1.3 / +1.1 / +0.9%` and `+7.2 / -1.2 / +0.9 / +0.1%`. Needles:
544,590 tokens `-0.6%` (7,818 -> 7,773 tok/s) and 989,775 tokens `-0.4%`
(7,451 -> 7,425), both PASS on both releases.

**3. The `stall-6` improvement is absent.** `stall-6` short-request TTFT p50
`-36%` is the claim. Our probe is a short stream opened beside a cold 545K
prefill. Because one sample looked like a regression, we took four on 1209:

| run | TTFT beside the prefill | gap p50 | gap max | gaps > 500 ms |
|---|---:|---:|---:|---:|
| 1126 | 1.006 s | 44.7 ms | 834.4 ms | **17** |
| 1209 #1 | 1.228 s | 47.3 ms | 800.0 ms | **17** |
| 1209 #2 | 1.014 s | 46.5 ms | 782.2 ms | **17** |
| 1209 #3 | 1.077 s | 46.3 ms | 1009.6 ms | **17** |
| 1209 #4 | 1.300 s | 46.6 ms | 792.5 ms | **17** |

1209's own spread is 1.01-1.30 s and the 1126 sample sits at the bottom of it,
so there is no regression either - the behaviour is unchanged. The interesting
part is that **`gaps_over_500ms` is exactly 17 in every run of both releases**,
which suggests it is a property of the probe's shape (a ~73 s prefill
interleaved with 50 short chunks) rather than something the scheduler moves.
Alone, the same stream has TTFT 0.13-0.15 s, gap p50 37 ms and zero gaps over
500 ms on both releases.

## Quality and fabric: unchanged

- A 75-task auto-scored suite (code executed against hidden asserts, JSON
  schema-checked, numeric answers matched, format constraints enforced):
  **72/75 on both**, failing the identical three.
- Vision + tool calls **7/7 on both**. Structured-output client checks
  **8/8 on both**.
- RoCE across the whole battery: **0 adaptive retransmissions and 0
  out-of-sequence on every rail of every node**, ~557 GB per rail on two nodes
  and ~538 GB on the third.
- Lowest `MemAvailable` on the head 7.10 -> 6.74 GiB.
- Warm boot after the first: within the shipped expectation. **First** boot is
  the exception - see below.

Two drifts worth recording rather than acting on: a thinking-path fixture set
that matched a 2026-11-06 reference 8/8 now matches 6/8 (all 8 still pass their
own checks), which is the kind of change the move to canonical vLLM with a new
PyTorch/CUDA would explain; and a loop-shaped prompt at max reasoning effort
that used to finish at 953 tokens now runs to a 12,000-token cap, while a
different one that used to be cut by repetition detection now completes. We
carry no detector overlay on this release, so these are the stock paths.

## Three findings for the project

### 1. The new model-snapshot check false-positives on a flattened snapshot layout

`spark_ds41f/config.py` validates the model snapshot from the **host** and
refused our start with, per worker:

```
ERROR: node2: the model snapshot <path>/snapshot has no config.json
ERROR: node2: the model snapshot ... links to files the cache does not hold (.gitattributes, LICENSE, README.md and 52 more)
ERROR: node2: the model snapshot ... lacks weight shards its index lists (model-00001-of-00048.safetensors and 43 more)
```

The weights were fine and 1126 had served from them for weeks. Every snapshot
entry is a relative symlink to `../../blobs/<name>`, which resolves **nowhere
on the host** but is correct **inside the container**: with
`<path>/snapshot -> /models` and `<path>/blobs -> /blobs`, the path
`/models/../../blobs/x` collapses through `/` to `/blobs/x`. The links were
written for a HuggingFace cache depth (`snapshots/<rev>/x -> ../../blobs/<sha>`)
and a flattened `{snapshot,blobs}` layout never adjusted them.

Our fix was one `..` instead of two - `../blobs/x` resolves in both views. But
the check as written will fail any site whose snapshot is container-correct and
host-dangling, with three errors that read like data corruption. Two options
that would help: resolve the links against the container mount layout the
engine will actually use, or say in `docs/setup.md` that snapshot symlinks must
resolve from the host path too. 1126 had no such check, so this only appears on
upgrade, at the least convenient moment.

### 2. A cold first boot takes ~17 minutes, almost all TileLang JIT

The first start on 1209 reached the API at **+1027.7 s**, spending the bulk of
it in `prepare.py` TileLang process compile waves (173-174 compile keys, 2
workers, `MemAvailable` steady ~14.3 GiB). Subsequent boots are back to the
expected range once the JIT cache is populated. Worth a sentence in the upgrade
guide: any site with a boot-time readiness gate under ~20 minutes will mark a
perfectly healthy first start as failed. Ours was 900 s and we raised it.

Engram tables were **not** rebuilt - 1209 keeps the same packed-table path and
per-shape/per-rank filenames, so the existing set was reused. That is the right
behaviour and is worth stating in the upgrade notes, because it changes the
disk the step needs from "image + a fresh table set" to "image only".

### 3. The `roce_gid_index` removal needs a warning about inline node maps

Upgrade step 2 says to delete `"roce_gid_index"` from every node entry. In the
per-node `*.local.json` maps each key is on its own line and a line delete is
harmless. In `config/nodes.json` the node entries are **inline**, so
`roce_gid_index` shares its line with `name`, `ssh_host`, `rank` and `head` -
a line delete takes those with it and leaves invalid JSON. We did exactly that
on four nodes and restored from backups. A key-precise edit works on both
layouts:

```sh
sed -i -e 's/"roce_gid_index": [0-9]*, //g' -e 's/, *"roce_gid_index": [0-9]*//g' <map>
python3 -c 'import json,sys; json.load(open(sys.argv[1]))' <map>
```

Our maps already carried `roce_subnets`, so the step was otherwise a pure
deletion with nothing new to work out.

## Contents

- `results/ab-1126-vs-1209-tp3-switched.md` - the full generated A/B table
  (throughput by concurrency and category, prefill, needles, idle decode,
  stall probe, quality, loop probe, memory, RoCE counters).
- `arm/tp3-switched-1209-site.json` - the arm, with site paths and addresses
  generalised.

# 1M context on tp3-triangle-4k

**Status: written, not booted.** Base commit: `9192e5d2e86` (candidate-90 `r10g`, image `spark-ds41f:exp-candidate-90-r10g`). A setting only: no build.

`tp3-triangle-4k` is the one shape that still stops at 262,144 tokens. The model, the image and the kernel do not need that limit: `tp1` serves 1M with the same 4K prompt chunks, and a four-node site served a 993K prompt on a 4 KiB-page kernel (`2026-10-17-site-tp4-4k-1017`).

## Change

One variable: `max_model_len` goes from 262,144 to 1,048,576. The 2.2 GiB KV pool, 8 sequences, 4K prompt chunks, the image and every environment variable stay (`tests/test_tp3_4k_context.py`).

One fix comes with it. `bin/spark doctor` told the two triangle shapes apart by the 262,144 limit, so it would have checked this profile against the 64 KiB triangle's settings. It now reads the kernel page size from the profile.

## What the pool holds

From `scripts/kv_capacity.py`:

| | 262,144 limit | 1,048,576 limit |
|---|---|---|
| Full-length requests at once | 8 (8.79) | 2 (2.27) |
| All 8 sequences at once, tokens each | 262,144 | 289,024 |

So nothing that fits today stops fitting. KV offload is off on this shape: a long prompt that is evicted has to be read again.

## What it should cost

Estimates, per node:

| Item | Memory |
|---|---|
| Rotary table for 1M positions | 0.41 GiB (`2026-12-20-tp1-tp2-1m-kv-prefill`) |
| Page and scheduler tables | 0.05 to 0.08 GiB (same record) |
| Indexer score scratch, 256 rows of 1M entries instead of 262K | 0 to 0.4 GiB: 512 MiB in place of 128 MiB, in an arena the experts' prefill already fills in part |

The lowest free memory recorded for the shape is 8.35 GiB (dgx1, release 1209), so about 7.4 GiB should remain. The guards stop the engine below 5 GiB at startup and 3 GiB while serving.

A 4K-chunk prompt reads at about 8,500 tok/s up to 262K (release 1209). At that rate 1M tokens take two minutes; deeper chunks are slower, so expect more.

## Run

Needs three nodes cabled as a triangle and booted into the 4 KiB-page kernel, with the image on each.

```sh
bin/spark --cluster-config experiments/2026-12-25-tp3-triangle-4k-1m/tp3-triangle-4k-dev.json cluster start --replace --empty-kv-cache --apply
```

1. **Memory:** free memory on each node once serving, and its lowest value through every step below.
2. **Depth:** a salted needle near 1M tokens (`experiments/2026-10-17-site-tp4-4k-1017/runs/needle_salted.py`), alone, then two at once.
3. **Same output:** `scripts/sonar_determinism.py`, compared with `experiments/2026-12-24-candidate-90/tp3-triangle-4k-dev.json` on the same nodes.
4. **Speed:** `bin/spark bench --suite release-tp3` on both profiles. The suite adds its 524,288 and 1,000,000 prompts by itself when the limit allows them.
5. A repeat boot.

## Pass

- Free memory stays above both guards on every node, with no swap growth.
- Both needles are found.
- Output is identical at the depths both profiles serve.
- No speed is worse at those depths.

If memory is short, the pool stays and the limit comes down.

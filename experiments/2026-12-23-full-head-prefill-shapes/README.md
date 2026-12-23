# Full-head prefill on two and three nodes per stage

**Status: not built, not run on a GPU.** Base: `efa7e9a3a45` (`exp/2026-12-22-candidate-88-performance`, r7).

During prefill on four or eight nodes, each node computes all 64 attention heads for its own rows. That made prefill 9 to 12% faster on `tp4-ring` (`2026-12-17-prefill-sp-full-heads`). The code required four nodes or more, and the record gives no reason. This branch removes that limit.

**Variable:** the prefill path on encoder layers, in `packages/spark_ds41`. Decode and mixed steps keep their kernels.

| Shape | Before | Here |
|---|---|---|
| `pp2-tp2-ring`, `pp2-tp2-switched` | split heads | full heads, no setting |
| `tp3-*`, `pp2-tp3-switched` | split heads | full heads when the shape sets `sp_prefill.uneven_full_heads` |
| `tp4-*`, `tp8-switched`, `pp2-tp4-switched` | full heads | unchanged |
| `tp2-*` | split heads | unchanged: expert offload needs the memory |
| `tp5` to `tp7-switched` | split heads | unchanged: some nodes hold no heads, which needs more code |

## Three nodes

Three nodes hold 24, 24 and 16 heads. Two things had to change:

- **Gathering the weights.** The last node pads its part to the common size, and the padding is dropped on arrival.
- **Rounding.** The output projection must round where each node's part ends, or prefill and decode disagree. The kernel takes that width as `shard_K` and adds the shorter last part after its loop. Other shapes do not pass it.

It is a setting because of the memory it needs. `tp3-switched` had 5.13 GiB free on 1209, too little for it.

## Memory

| Nodes per stage | Extra weights per node | Expected in total |
|---|---:|---:|
| 2 | 1.80 GiB | about 2.4 GiB |
| 3 | 1.70 GiB | about 2.3 GiB |
| 4 | 1.60 GiB | 2.2 GiB, measured |

The first column is arithmetic. The second scales it by what four nodes measured.

- `pp2-tp2-ring` had 10.39 GiB free on 1209, so it should keep about 8. Only the first stage pays.
- `tp3-triangle` had 6.64 GiB free on its head on 1209. Its profile here cuts the KV pool from 5,268,045,824 to 4,026,531,840 bytes, which leaves about 5.5 GiB. The startup guard stops a node at 5. The smaller pool holds 3.4 full contexts instead of 4.7. The control uses the same pool.

## Run

Build once, from the pushed commit:

```bash
bin/spark --cluster-config experiments/2026-12-23-full-head-prefill-shapes/tp4.json build prepare
bin/spark --cluster-config experiments/2026-12-23-full-head-prefill-shapes/tp4.json build check
bin/spark --cluster-config experiments/2026-12-23-full-head-prefill-shapes/tp4.json build image --apply
```

If other package changes are merged first, run `build prepare --lock` to renew the package digest.

| Order | What | Cabling |
|---|---|---|
| 1 | Release tests, above all `test_deepseek_v4_1_attention.py`: its `[2]` and `[3]` cases compare this path with the split one bit for bit | one GPU |
| 2 | `gate-tp4.json` | ring |
| 3 | `gate-pp2-tp2-ring.json` | ring |
| 4 | `screen-pp2-tp2-ring.json` | ring |
| 5 | `gate-tp3-triangle.json` | triangle |
| 6 | `screen-tp3-triangle.json` | triangle |

**Stop** at any difference in greedy output. On `tp8-switched` this path gave a second result for one prompt because decode used another attention kernel (`2026-12-22-one-attention-kernel`). Two, three and four nodes use the same chunk size on every route, so the same fault is not expected.

**Pass:**

- `tp4-ring` gives candidate-88's output hashes.
- Prefill at 32K and up is faster on both boots, by more than its interval.
- Decode is level, and every node stays above the 4 GiB bench floor.

**Watch the mixed runs.** A step with both prefill and decode rows cannot use the full weights, and the split ones it used before are no longer kept. It falls back to a slower exchange, as four nodes already do. The pipeline shapes do not pause prefill for decode, so they have more of these steps.

## When it passes

- `tp3-triangle` and `pp2-tp3-switched`: set `sp_prefill.uneven_full_heads`, and the smaller KV pool on `tp3-triangle`, in `config/cluster.json`. `pp2-tp3-switched` had 29 GiB free on 1209.
- Delete those shapes from `EXCEPTIONS` in `tests/test_fast_paths.py`. That test, new here, fails when a shape misses a fast path with no recorded reason.

## Checks

**Done, on a CPU without PyTorch:**

- The host suite: 1,203 tests, no failures.
- The rule that turns the path on, run for one to eight nodes with stand-ins for PyTorch. Every node reaches the same answer.
- A Python model of the kernel's sum on 20,000 random rows, against each node's part summed alone: no difference for two, three or four nodes. Rounding at the four-node boundaries instead would have changed 42% of the three-node rows.
- Every profile differs from its control only in the settings named here, and the five specs plan without errors apart from the site node maps, which this checkout does not have.

**Not done:** compiling the changed kernel, the image, every test that needs PyTorch or a GPU, and every measurement.

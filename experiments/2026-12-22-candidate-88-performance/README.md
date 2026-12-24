# candidate-88 performance changes

**Status: built and live-verified across `tp4-ring`, `tp4-switched`, `tp3-switched`, `tp6-switched`, `tp2-switched`, and `tp1` (`spark-ds41f:exp-candidate-88-performance-r9d` / `r9e`).** Base commit: `origin/candidate-88` (`4ccaf92b6dc`). All 1,331 host unit tests and the 247-file release test gate pass. Consolidated pure-TP candidate (`12` pure-TP shapes; pipeline-parallel `pp2-*` shapes retired in `experiments/2026-12-24-drop-pp-shapes`).

## Changes in the image

1. **One shared-experts stream per device** (merged from `exp/2026-12-21-shared-experts-stream`). candidate-88 still creates one CUDA stream per MoE layer, 41 in all, which `bd8f30cc612` introduced. On 1221 this slowed every step in which a new prompt joins running streams. The fix alone, on 1221:

   | Suite, output tok/s | 1209 | 1221 | Fix, boot 1 | Fix, boot 2 |
   |---|---:|---:|---:|---:|
   | 32 streams | 375.5 | 288.6 | 380.8 | 381.7 |
   | 24 streams | 330.8 | 265.5 | 335.2 | 335.0 |
   | 16 streams | 282.1 | 242.7 | 287.3 | not run yet |
   | 8 streams | 215.1 | 198.6 | 218.2 | not run yet |

2. **One allocator flush per large prefill** (`0047` and `SparkModelRunnerMixin._spark_post_prefill_flush_due`). An eager prefill step above 192 rows made the next decode step collect garbage, empty the CUDA cache and trim the heap. The 192 counts decode rows too. The new rule waits for a prompt's last chunk and skips steps of 4,096 rows or fewer. Flushes, old rule then new, from replaying request traces through the real method:

   | Trace, beside 8 running streams | Old | New |
   |---|---:|---:|
   | 131,072-token prompt in 18,432-token chunks | 8 | 1 |
   | One 150-token turn | 1 | 0 |
   | One 1,024-token turn | 1 | 0 |
   | One 8,192-token turn | 1 | 1 |

   candidate-53 measured a flush at 32-35 ms of blocked host time plus 61-67 ms for the next prefill to map memory again, with 1.5 GiB freed. If that still holds, the 131K prompt saves about 0.7 s. In-flight chunked prefills are tracked by request ID (`_inflight_prefill_reqs`), so an interleaved short arrival under `prefill_yield: short` does not flush mid-prefill, while an aborted or preempted chunked prefill still flushes on the next decode step (or reclaims UMA memory immediately if no active requests remain). Watch minimum `MemAvailable`: cached blocks stay longer.

## Steering vector

The steered name uses msuiche's corrected L1-30 vector (`glp.dsv41-flash-1214-GLP-40-L1-30.gguf`) at alpha 1.25 instead of L1-39 at 0.75, at every shape that serves it ([the sweep](../2026-12-23-glp-l1-30/README.md): 0/48 Chinese thinking-on leaks, 60/60 strict tool pass, 55.2% AdvBench `judge_yes`), with per-layer `AB_FFN` and `DirectRoCE` FFN gating (`#1493`) preserving both fusions on unsteered layers `0` and `31..39`.

## Arms

Each differs from `tp4-dev.json` (or `tp4.json` / shape base) in one setting.

| Profile | Setting | Question |
|---|---|---|
| `tp4-segments-2.json` | Prefill pauses every 2 layers | Are streams smoother during a long prefill, and what does the prefill lose? candidate-85-r5, with 32K chunks: decode step p90 0.705 to 0.509 s, prefill beside streams 8,213 to 7,548 tok/s |
| `tp4-kv-18g.json` | KV pool 16.5 to 18.5 GiB a rank | Does it boot and hold? The fix's boot 1 left 12.2 GiB on dgx1 at its lowest, so expect about 10 |
| `tp4-regular-collectives.json` | `direct_roce: false` | First-token test, below |
| `tp4-prefetch-256.json` | `l2_prefetch.max_tokens: 256` | First-token test, below |
| `tp4-priority.json` | `--scheduling-policy priority` | Priority running-loop encoder eviction check (`#1467`) |
| `tp2-direct.json` | `tp2-direct` shape | Dynamic 5/7 draft synchronization across TP ranks |
| `tp1.json` | `tp1` shape | Offload 60 s Disk-Engram deadline and deferred display allocation |

## Open: first token of one short prompt

In `bin/spark bench`, one 68-75 token prompt waited 168-182 ms through r11d and 230-269 ms on 1221. Two such prompts together take about 202 ms on 1221, so the slow path ends between 75 and 136 rows. The single-stream suite sends 15-29 tokens and moved only 108 to 119 ms, back to 110 with change 1. No recorded run sends one prompt of 30 to 600 tokens.

Two paths changed between r11d and r13z4 and cover that range:

- From 48 to 128 rows a step uses both the ring RDMA wait kernel and the async Sinkhorn split. Outside a captured graph, each rank launches these from its host.
- r11e lowered the L2 prefetch limit from 256 to 64 rows. This alone does not explain why two prompts are faster than one.

Neither is confirmed. `first-token.json` runs the new `short-prefill` suite (10 sizes, about 30 to 530 prompt tokens) on the control and on one arm for each.

## What r4 shows

r4's `prose-c1` of 101 tok/s is not a lost speedup. That point repeats one prompt, and r4 wrote another text (`2e8ae714`) than 1221 (`8979e847`). A build two hours before r4 that wrote 1221's text decoded at 91.9 tok/s, against 92.5 on 1221. On the 256-prompt single-stream suite, a build from the evening before r4 decoded at 93.0 tok/s, and 1221 at 92.6 and 93.0. `bin/spark bench` now names the points whose text differs from the reference.

No record compares 1221's decode text with DeepSeek's reference arithmetic.

## Local checks

- `python3 -m unittest discover -s tests -p 'test_*.py'`: 1,142 passed or skipped (2 skipped), 0 failed.
- `0047` applies to the `model_runner.py` that dgx1 prepared for candidate-88 (sha256 `c40535430507`) and reproduces the edited file. The full series has not been applied.
- The flush method and its package test ran with real NumPy on a stand-in class. The stream helper and its package test ran with real PyTorch and a stand-in stream.
- The package's own test suite needs vLLM and has not run.

## To measure

The vLLM patch head, tree and image label are empty until the series is applied on a build host.

```sh
arm=experiments/2026-12-22-candidate-88-performance
bin/spark --cluster-config "$arm/tp4.json" build prepare --only vllm --lock
bin/spark --cluster-config "$arm/tp4.json" build check
python3 scripts/lab.py run "$arm/qualify-tp4.json" --dry-run
python3 scripts/lab.py run "$arm/first-token.json" --dry-run
```

1. Release tests and determinism on the image.
2. `qualify-tp4.json`: two boots against 1221, then against 1209. Pass: 8, 16, 24 and 32 streams at or above 1209.
3. `first-token.json`: three boots.
4. `tp4-segments-2.json` and `tp4-kv-18g.json`, two boots each.

A comparison with 1221 cannot separate change 1, change 2 and the stabilization patches. Judge change 2 by the stall steps and by minimum `MemAvailable`, against the stream fix's two boots.

# tp3-triangle-4k decode: spark-ds41f-1214 vs spark-ds41f-1221 (site report)

## Summary

Site measurement of the two released builds on a 3-node switchless triangle
(`tp3-triangle-4k`), both serving `deepseek-ai/DeepSeek-V4.1-Flash-1214` at 262,144
context. Under the recorded decode suite's prompt shape (one prompt shared by all
8 concurrent streams, `distinct_outputs: 1`) with thinking on, 1221 measured
**+14.4% prose** and **+9.7% code** aggregate decode throughput over 1214 at c8.
With 8 distinct prompts (mixed traffic) the two builds are within ~3% of each
other. This is a site report, not a request to change anything upstream.

## Releases and arms

| | `spark-ds41f-1214` | `spark-ds41f-1221` |
| --- | --- | --- |
| image | `spark-ds41f:1214` | `spark-ds41f:1221` |
| deployment commit | `585cf27ce4ceaa7bc083a3b6899d7c99daf05406` | `4167330a5ed427130c5c40873842bafc83b9b189` |
| shape | `tp3-triangle-4k` | `tp3-triangle-4k` |
| model | `DeepSeek-V4.1-Flash-1214` @ `8108c1f4` | same |
| serve option | `--gpu-memory-utilization 0.78` | `--gpu-memory-utilization 0.82` |
| comm | shape default: NCCL-ring (`VLLM_DISABLE_PYNCCL=0`) | site arm: `VLLM_DISABLE_PYNCCL=0`, `SPARKNET_ROCE_DIRECT_MESH_MB` unset |
| extra endpoints | none | `deepseek-v4.1-flash-weightless` (GLP alpha 0.75), `deepseek-v4.1-flash-lite` |

## Environment (deviations from the promoted profile)

- 3x DGX Spark (GB10), switchless triangle, TP=3, 262,144 context, `max_num_seqs` 8.
- Kernel `7.0.0-1027-nvidia` (stock 4 KiB pages), driver `580.196.07`. The recipe
  pins `7.0.0-1019-nvidia`; `doctor` warns.
- No fan-control service installed; node temperatures 60–69 °C during the runs.
- 1214 at util 0.82 was stopped by the steady memguard on its first generation at
  this site; the 1214 runs here use 0.78.
- 1221's default `tp3-triangle` comm is SparkNet one-shot + DirectMesh
  (`VLLM_DISABLE_PYNCCL=1`). On this triangle fabric it fails at start
  (`roce_mesh flag wait timeout`), so the 1221 arm runs NCCL-ring. See #1473 for
  the tp3-switched DirectMesh decode regression.
- 1221 also serves the GLP `deepseek-v4.1-flash-weightless` endpoint (msuiche
  GLP-L40, alpha 0.75, sha256 `b2864d11…`). The stock endpoint is unaffected: the
  pre-GLP same-prompt run on the same arm read 454.5 prose / 598.8 code, inside
  the run-to-run spread.

## Workloads

- HTTP-only harness against the live head endpoint (`/v1/chat/completions`,
  streaming with `include_usage`); no cluster lifecycle.
- Cases: the repo's decode prompt pair (`spark_ds41f/sonar.py`
  `DISTINCT_PROSE_PROMPTS[0]` / `DISTINCT_CODE_PROMPTS[0]`).
- `max_tokens=256`, `temperature=0`, `chat_template_kwargs={"thinking": true}`.
- Same-prompt shape: one prompt sent to all 8 concurrent streams (matches the
  recorded decode suite, where every decode point carries `distinct_outputs: 1`).
  3 rounds per case, warmup discarded.
- Distinct shape: 8 distinct prompts (mixed traffic), 3 rounds per case.
- Probe: engine `/metrics` deltas around each round for `step_ms`,
  `tokens_per_step`, `accepted_per_verified`, TTFT.

## Results — c8, thinking on, one prompt x8 (3 rounds, median [range])

| release | prose agg tok/s | code agg tok/s | prose step_ms | prose tok/step | prose acc | code step_ms | code tok/step | code acc | ttft prose/code |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1214 | 394.2 [387.6–399.2] | 535.9 [485.2–623.6] | 39.10 | 19.45 | 0.55 | 49.88 | 35.31 | 0.78 | 0.37 / 0.39 |
| 1221 | 450.9 [443.3–452.7] | 587.8 [487.6–618.7] | 38.34 | 21.36 | 0.60 | 48.14 | 37.49 | 0.74 | 0.31 / 0.33 |

Recorded decode point for reference (`2026-12-09-spark-ds41f-1209-tp34k`):
prose-c8 392.2, code-c8 465.2, both `distinct_outputs: 1`.

Distinct prompts (mixed traffic), c8:

| release | prose agg tok/s | code agg tok/s |
| --- | ---: | ---: |
| 1214 | 191.7 [191.0–196.8] | 256.1 [253.2–257.1] |
| 1221 | 192.8 [190.1–197.6] | 262.1 [258.9–264.7] |

## Runs not counted

- Cold start: the first pass after `cluster start` reads ~0.55–0.6× (1221: prose
  254.4, code 343.3; probe step 58.1 ms). Both releases were measured after ~5 min
  of warm-up; those cold passes are discarded.
- 1214 at util 0.82: stopped by the steady memguard on first generation (no
  numbers).

## Conclusion

On this site, 1221 is not slower than 1214 on `tp3-triangle-4k`: with NCCL-ring
comm and the recorded same-prompt decode shape it is +14.4% (prose) / +9.7%
(code) at c8; with mixed traffic the two are within noise. The 1221 numbers here
required the NCCL-ring drift; the release's DirectMesh default did not start on
this fabric.

## Receipts

- [bench-1214-sameprompt.jsonl](bench-1214-sameprompt.jsonl)
- [probe-1214-sameprompt.jsonl](probe-1214-sameprompt.jsonl)
- [bench-1214-distinct.jsonl](bench-1214-distinct.jsonl)
- [bench-1221-sameprompt.jsonl](bench-1221-sameprompt.jsonl)
- [probe-1221-sameprompt.jsonl](probe-1221-sameprompt.jsonl)
- [bench-1221-distinct.jsonl](bench-1221-distinct.jsonl)

Harness scripts: [harness/bench_sameprompt.py](harness/bench_sameprompt.py),
[harness/bench_distinct.py](harness/bench_distinct.py),
[harness/probe_sameprompt.py](harness/probe_sameprompt.py). They read the case
prompts from `/tmp/ring_prompts.json` (extracted from `spark_ds41f/sonar.py`) and
write receipts to `/tmp/ring_*.jsonl`; `URL` is the head node's
`/v1/chat/completions`.

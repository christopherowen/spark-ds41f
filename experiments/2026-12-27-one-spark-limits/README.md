# What three one-Spark ideas could gain at best

**Status: measured, 2026-12-28. Nothing here is promoted.** Base commit: `0bf3e1ad14b` (`exp/2026-12-27-candidate-91`, r3), profile `experiments/2026-12-27-candidate-91/tp1.json`.

| Idea | Result | Decision |
| --- | --- | --- |
| Lend idle conversation memory to the experts | 123 more experts: +1 to 2% with one stream, +1.5% (prose) and +4.4% (code) with four, on both boots | build it, after the prompt buffers, which are larger and simpler (`experiments/2026-12-28-prompt-buffers`) |
| Copied text at most 30 drafts long | copying +4 to 5%, but four code requests after copying -7 to -11% | no: it fails its rule |
| Read each expert once for two prompt chunks | a 60K chunk reads 17% less; prompts of 104K tokens and more 7 to 11% faster, those of 24K to 29K 5% slower, answers 4 to 6% slower with one stream (446 fewer experts) | decide with the prompt buffers in place |

Each of these ideas for `tp1` needs either a setting or a good deal of new code. This experiment measures the most each could gain, before any of that code is written.

| Idea | Arm | One variable | Build or adopt it if |
| --- | --- | --- | --- |
| Run several prompt chunks through layers 0 to 9, then all through 10 to 19, so that each expert is read once for all of them (a better grouping is below) | `gpu-marks.json` | none: the GPU's waits in 32K chunks are timed | the waits that grouping can remove are 10% or more of a chunk |
| Lend idle conversation memory to the experts | `kv-to-slots.json` | four fifths of the KV cache hold 123 more experts for good | decode gains 2% or more with one stream or with four, on both boots |
| Copied text at most 30 drafts long, as on three and more Sparks, instead of 15 | `copy30.json` | `copy_drafts_max_drafts` | copying gains 3% or more on both boots, and nothing else loses more than the base's own spread |

No arm may leave less than 2.5 GiB available.

## Results

sp5, 2026-12-27 23:45 to 2026-12-28 03:08 UTC. Rates are tok/s after the first token (harmonic mean over a group's requests), then the mean time to the first token. Every answer at temperature 0 is the same, by hash, in all boots of all arms.

| Group | base | copy30 | kv-to-slots | 60K chunks |
|---|---:|---:|---:|---:|
| copy, 1 stream | 32.90, 33.22 | 34.45, 34.41 | | |
| copy, 4 streams | 31.49, 31.17 | 32.69, 32.84 | | |
| prose, 1 stream, first | 17.18, 17.19, 17.09, 17.10 | 17.14 | 17.33, 17.27 | 16.43, 16.51 |
| code, 1 stream, first | 21.27, 21.29, 21.24, 21.29 | 21.27 | 21.67, 21.65 | 19.97, 20.10 |
| prose, 4 streams, first | 26.02, 25.77 | 26.04 | 26.43, 26.14 | |
| code, 4 streams, first | 28.76, 28.56 | 28.45 | 30.07, 29.75 | |
| prose, 4 streams, after copying | 25.20, 25.34, 25.48 | 24.77, 24.72 | | |
| code, 4 streams, after copying | 26.37, 25.95, 26.52 | 23.44, 24.39 | | |
| prompts of 24K to 29K tokens | 16.07, 16.06 s | | | 16.79, 16.80 s |
| prompts of 104K to 114K tokens | 42.96, 43.00 s | | | 38.51, 38.38 s |
| a prompt of 382K tokens | 128.3, 128.7 s | | | 120.1, 120.1 s |

"First" means that no copy group ran before; the base values without one come from `base-3`, `base-4` and `skip-1`, `skip-2`, whose only difference is the start.

- **Copying costs later work, at either limit.** The same four code requests are 8% slower after the copy groups with 15 drafts, and 15 to 18% with 30. Why is not known. The counts of experts that run together take every pair of a step, and a step with a long copied passage has many experts.
- **60K chunks** are 61,440 tokens: 65,536 rows exceed the 65,535 blocks a launch may have in one dimension (`swiglu_clamp_cast_kernel`). A steady chunk takes 16.8 to 17.2 s and 78 GB, a 32K chunk 9.7 to 10.1 s and 55 GB: 8% faster a token.
- **GPU waits in 32K chunks** are 1.1 to 1.3 s of 9.7 to 10.1 s, about 12%.
- **Buffers sized by the chunk** (`live-blocks-2`) hold 2.3 GiB at 32K for good. `experiments/2026-12-28-prompt-buffers` gives that memory to the experts.
- `available` never fell below 3.3 GiB in any arm.

### Boots that failed or do not count

| Boot | Why |
|---|---|
| `kv-to-slots-1` | the KV cache of 0.5 GiB cannot hold one request of the 196,608 tokens it still allowed; the context became 16,384 |
| `kv-to-slots-2` | the 32K chunk did not fit the shortened context of 16,384; the arm then ran with chunks of 16,384 |
| `chunk-64k-1` | the KV cache was 0.2 GiB too small for one chunk |
| `chunk-64k-2`, `-3` | stopped by the memory guard: the chunk's own buffers were not counted |
| `gpu-marks-64k-1` | started, then the first prompt failed on the 65,535 limit |
| `live-blocks-1` | mistake in the listing |
| `base-2`, groups warm and copy | the node ran its weekly `fstrim` from 00:42:27 to 00:48:44 UTC; 13 to 25% slower. The table leaves them out |

## Grouped prompt chunks: simulated

A chunk of 32K tokens uses about 7,300 of the 7,680 experts of layers 0 to 19, and about 4,700 slots hold experts while a prompt runs. The recorded steady chunks read 2,590 to 2,636 experts, 50 GB (`experiments/2026-12-26-expert-read-options/runs/traces/32k-lend-t1.chunks.txt`). That is already the least possible for chunks that run one after the other: 7,300 - 4,700.

With the layers in two halves, a group of chunks reads that much twice, once per change of half, whatever its size. So two chunks a group gain nothing and more chunks divide it. Each held chunk needs 51,296 bytes a token (hidden state, residual and mixes), 1.6 GiB, which the slots have to give up. The reads also come in two bursts, each during about 4 s of GPU work, instead of evenly.

`chunks.py` plays both orders through one drive queue and the GPU, with the best possible choice of which expert leaves. It gives 9.5 to 9.9 s for today's chunk, where the traces have 9.0 to 9.6 s. Change of the prompt's speed in the steady part:

| Chunks a group | Memory held | 8.0 s of GPU work a chunk | 8.6 s | 9.2 s |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3.1 GiB | -2% | -2% | -2 to -1% |
| 3 | 4.7 GiB | +1 to +3% | +1 to +2% | 0 to +1% |
| 4 | 6.3 GiB | +2 to +4% | +1 to +3% | 0 to +2% |
| 6 | 9.4 GiB | +5 to +9% | +3 to +7% | +2 to +5% |

Ranges are for a drive of 10.0 and 8.7 GB/s. The GPU work of a 32K chunk is not measured, only that of a 16K chunk (4.0 to 4.6 s), so `gpu-marks.json` measures it.

### The whole group through each layer

Halves are the wrong grouping. If all chunks of a group pass through one layer before the next layer starts, each expert is needed only while its layer runs, and a group reads the 2,600 missing experts once instead of twice. The held state is the same. `chunks_by_layer.py`, with the same assumptions, from a cold start:

| Prompt | Chunks a group | Read a chunk | Whole time, by drive (10.0 and 8.7 GB/s) and GPU work (8.0 to 9.2 s a chunk) |
| --- | ---: | ---: | ---: |
| 4 chunks, 128K tokens | 1 (today) | 78 GB | 40 to 46 s |
| | 2 | 51 GB | 32 to 37 s, 15 to 30% faster |
| | 4 | 37 GB | the same as 2: the GPU is then the limit |
| 24 chunks, 768K tokens | 1 (today) | 62 GB | 219 to 252 s |
| | 2 | 33 to 35 GB | 192 to 221 s, 7 to 21% faster |

So two chunks a group are enough, and they hold 3.1 GiB of state, 1.6 GiB more than one chunk. The simulation leaves out layers 20 to 39 of the last chunk, which cost the same either way. This is worth building, whatever `gpu-marks.json` shows for halves.

## Commands

On one Spark, at one pushed commit, with Sonar's checkout (`config/sonar.json`'s revision) for the prompts' text:

```bash
SONAR=$HOME/spark-lab/sonar experiments/2026-12-27-one-spark-limits/block.sh <output folder>
```

`block.sh` lists the boots, two an arm, in an order that mirrors itself so that a slow drift of the node falls on all arms alike. It also boots `skip.json`, the start-up change of `experiments/2026-12-27-skip-prepared-experts`. Every arm runs in the r1 image, whose vLLM is r3's, with `spark_ds41` mounted from Git.

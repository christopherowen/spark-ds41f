# What three one-Spark ideas could gain at best

**Status: simulated; the timed runs have not been made yet.** Base commit: `0bf3e1ad14b` (`exp/2026-12-27-candidate-91`, r3), profile `experiments/2026-12-27-candidate-91/tp1.json`.

Each of these ideas for `tp1` needs either a setting or a good deal of new code. This experiment measures the most each could gain, before any of that code is written.

| Idea | Arm | One variable | Build or adopt it if |
| --- | --- | --- | --- |
| Run several prompt chunks through layers 0 to 9, then all through 10 to 19, so that each expert is read once for all of them (a better grouping is below) | `gpu-marks.json` | none: the GPU's waits in 32K chunks are timed | the waits that grouping can remove are 10% or more of a chunk |
| Lend idle conversation memory to the experts | `kv-to-slots.json` | four fifths of the KV cache hold 123 more experts for good | decode gains 2% or more with one stream or with four, on both boots |
| Copied text at most 30 drafts long, as on three and more Sparks, instead of 15 | `copy30.json` | `copy_drafts_max_drafts` | copying gains 3% or more on both boots, and nothing else loses more than the base's own spread |

No arm may leave less than 2.5 GiB available.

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

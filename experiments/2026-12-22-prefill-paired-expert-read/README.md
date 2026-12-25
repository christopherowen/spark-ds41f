# Read the routed experts once for two prefill chunks

**Status: not built, not measured on a GPU.** Contains GPU kernel source that has never been compiled. Base commit: the idle-steering overlap fix (`8f4ccc31845`).

**One variable:** how many prompt tokens share one pass over the routed experts' gate/up weights when a prompt has the engine to itself: 18,432 before, 36,864 here.

## Why

In the r13w trace the gate/up pass (`ws_gate_up_96`) takes 10.6 ms a layer, 20 layers a chunk: 212 ms of a 1,050 ms chunk. For 18,368 rows it reads about 1.7 GB of activations and 1.13 GB of weights, about 267 GB/s, which is the memory limit. The weights are the same for every chunk. Reading them once for two chunks removes 0.57 GB a chunk and layer, at most 42 ms a chunk, **4%**.

A longer chunk alone does not get this. The down pass keeps one 1 KiB sum a row in L2, and 36,864 rows need 36 MiB of a 24 MiB cache. `long-step-only.json` measures that case.

## Change

- **Routed experts.** A call longer than 23,552 rows dispatches each half of its rows into its own tiles. The gate/up pass launches both halves' tiles expert by expert (`merged_tile_launches`), so an expert's weights stay in L2 for both. The down pass then runs once for each half and band, so its sums still fit.
- **Kernel.** `ws_gate_up_96` gains a `tile_launches` mode that reads its tile from the launch list. Without it the kernel computes what it did.
- **Scheduler.** New setting `scheduler.shared_prefill_chunk_tokens`. A prompt takes `long_prefill_token_threshold` tokens a step only when nothing else is running or waiting, and this many otherwise.

The 5, 7 and 8-node shapes already run 32,768-token chunks, so they would use the paired path too. They need their own check.

## Costs

- A prompt that arrives during a long step waits for all of it: up to about 2.1 s, against 1.05 s today.
- The mesh slab grows from 544 to 960 MB, and the step's scratch roughly doubles. The profile takes 3 GiB from the KV pool (16.5 to 13.5 GiB). That is an estimate, not a measured peak.
- Chunk boundaries now depend on load for more prompts, so drift needs a check. Both lengths end chunks on multiples of 18,432.

## Checks

`test_deepseek_v4_1_paired_expert_read.py` replaces the GPU kernels with CPU references. It checks one gate/up pass, each expert's tiles in one run, two down passes a band on the right rows and counters, and sums equal to a direct calculation. `test_aligned_prefill_chunks.py` covers the chunk length by load. Both ran with stand-ins for vLLM and TileLang.

## To measure

First compile `ws_gate_up_96` with `tile_launches` and compare a paired call bit for bit with two 18,432-row calls. Then `prefill.json`: the idle-steering control, the longer step alone, and this image twice. Compare 131K and 262K time to first token, stalls of a prompt sent mid-prefill, and peak memory on every rank.

# One Spark: the whole set of 2026-12-28 against candidate-91 r13

- **Date:** 2026-12-28
- **Status:** done on one Spark. The repaired set (`dc0597a3b74`, 5,816 slots) is faster in every group and gives the same answers. One boot of the first version hung for 19 s, and its cause can also
  give wrong words; both are explained below, and the parts that caused it are taken out or repaired
- **Base commit:** `c08cf507ade` (candidate-91 r13), shape `tp1` with 64 KiB pages, 5,640 expert slots
- **One variable:** the set `2c5b6873489` (`exp/2026-12-28-one-spark-gains`): its `packages/spark_ds41`, the vLLM patch for the tokenizers and the slots that its freed memory gives

## What is in the set

| Part | Record |
|---|---|
| The first read of a missing expert leaves before its slot is chosen; the experts of rejected drafts keep their place | `2026-12-28-one-spark-decode` |
| 96-row prompt kernels from 2,048 rows where experts live in slots | `2026-12-28-tall-prompt-kernels` |
| Freed memory, given to expert slots | `2026-12-28-memory-for-experts` |

## Method

Both arms run in the image of r12 (`spark-ds41f:exp-candidate-91-r12`) with the arm's `spark_ds41` mounted over the image's; r13 differs from r12 only there.
The readers in C are built from the mounted source at the first use (ABI 12 and 8 without, 13 and 9 with the set); each boot records which ones its processes have loaded.

1. Unit tests of the set: all of `tests/kernels/moe` and `tests/v1/worker`, the readers, the guesses, the Engram rows, the loaders and the renderer pool, that one with the patched tokenizer files.
   A test counts as failed if it fails again alone and passes with r13.
2. Boots in the order without, sizing, with, with, without. The sizing boot has the set and 5,640 slots; `size_slots.py` gives the set as many more slots as leave no less memory available than the
   first boot without had, on short and on long prompts, less 0.1 GiB for the spread, and at least 3.3 GiB while starting.
3. Every boot answers the same 52 requests at temperature 0: 4 to warm up, 16 alone, 16 in groups of four, 6 to the low-latency model, 6 prompts of 400 to 3,500 tokens, 2 of about 30,000 and 2 of about
   120,000. The long texts are the documents of `917ff6c7bd0`, as in `2026-12-28-memory-for-experts`.

## Rule, written before the runs

Everything stops at a test that fails only with the set, at a boot that fails, and at an answer of the normal model that differs from the first boot's.
Then boots with parts left out find the cause, the freed memory first (`f952a8872d0` is the set without it).
A group counts as faster or slower only if both boots with the set are on the same side of both without.
A start that fails once is tried once more and named: the first start of new kernels compiles them beside the loaded model.

## Results: four boots

Tokens a second from the first token on, mean over each group (`compare.py`):

| | without 1 | without 2 | with 1 | with 2 | change |
|---|---:|---:|---:|---:|---:|
| one request, prose | 18.45 | 18.52 | 19.47 | 19.47 | +5.3% |
| one request, code | 22.47 | 22.55 | 24.08 | 24.02 | +6.8% |
| one request, low-latency name | 30.11 | 30.41 | 32.22 | 31.96 | +6.0% |
| four requests, prose | 28.44 | 28.43 | 30.06 | 30.00 | +5.6% |
| four requests, code | 28.54 | 28.70 | 30.80 | 30.49 | +7.1% |
| after prompts of 400 to 3,500 tokens | 18.58 | 18.57 | 19.87 | 20.46 | +8.5% |
| after prompts of about 30,000 | 18.90 | 18.71 | 19.81 | 19.77 | +5.3% |
| after prompts of about 120,000 | 18.42 | 18.11 | 19.34 | 19.66 | +6.8% |
| the first four requests after the start | 19.35 | 19.63 | **15.01** | 20.84 | |
| the same without the very first | 20.82 | 21.00 | 22.31 | 22.36 | +6.8% |

The first token comes 2 to 5% sooner in every group. The set reads 6 to 11% less from the drive after the first token. The 46 answers of the usual name are identical in all four boots; those
of the low-latency name differ between the two boots without the set as well. The lowest MemAvailable while serving is 3.48 and 3.72 GiB without, 4.05 and 3.97 with.
These numbers are for 5,836 slots, 55 of which the token table paid for.

Tests: 4,519 passed, 5 skipped. Two files fail with r13's package in the same way: `test_prefill_memory_decoupling.py` (its path to the repository's root) and three tests of `test_prompt_memory.py`.

## Results: the stack with and without the freed memory

On 2026-12-28 and 29 on dgx3, after the host memory was made safe. Without: `bc9c20312fd` (the combined one-Spark branch), 5,640 slots, 526 of them for prompts. With: `dc0597a3b74`, the same and this memory work, 5,816 slots, 563 for prompts.

| tokens a second from the first token on | without 2 | without 3 | with 1 | with 2 | change |
|---|---:|---:|---:|---:|---:|
| one request, prose | 19.70 | 19.81 | 19.98 | 20.00 | +1.2% |
| one request, code | 24.14 | 24.06 | 24.60 | 24.56 | +2.0% |
| one request, low-latency name | 33.03 | 33.30 | 33.86 | 33.87 | +2.1% |
| four requests, prose | 30.19 | 30.34 | 31.63 | 31.48 | +4.3% |
| four requests, code | 31.75 | 31.87 | 33.35 | 32.80 | +4.0% |
| after prompts of 400 to 3,500 tokens | 20.08 | 20.13 | 20.40 | 20.57 | +1.9% |
| after prompts of about 30,000 | 20.22 | 19.97 | 20.26 | 20.30 | +0.9% |
| after prompts of about 120,000 | 19.42 | 19.62 | 19.79 | 19.74 | +1.3% |
| the first four requests after the start | 20.98 | 20.92 | 21.24 | 21.36 | +1.7% |

- Both boots with the memory beat both without in every group. The first token comes 1 to 6% sooner, and 3 to 6% less is read from the drive after it. The number of drafted tokens is the same.
- The 46 answers of the usual name are identical in all five boots. Those of the low-latency name differ between two boots without the memory as well.
- **Order:** without 1, with 1, without 2, with 2, without 3. A search over the node's file system ran during the first requests of "without 1" (23:55:20 to 23:56:52 UTC), so its speeds are left out and "without 3" was added. It is in the
  files as `base-1`; most of its speeds are 0.3 to 2.3% below the other two's.
- **Yardstick from replays** (`2026-12-29-one-eviction-rule`): 176 more slots should give about 2.1% with one request and 4.4% with four. Measured: 1.6% and 4.2%.

**How many slots.** Computed were 5,781: the 5,836 of the first series less the 55 that the token rows had paid for. A short boot of each kind then showed more room, and the start decided the new number:

| lowest MemAvailable, GiB | without, 5,640 | with, 5,781 |
|---|---:|---:|
| new prompt of 1,999 tokens | 3.04 | 4.28 |
| of 3,489 | 2.85 | 4.08 |
| of 4,045 and 4,049 | 2.71 | 3.95 |
| prompts of about 120,000 | 3.50 | 4.65 |
| while starting | 3.14 | 3.89 |

35 more slots of 17.3 MiB leave 3.3 GiB while starting, the least that `size_slots.py` allows. Prompts just under 4,096 tokens leave the least while serving, because the slots keep their memory beside such a step's buffers.

A last short boot with 5,816 slots and the same prompts confirmed it: 3.64, 3.46, 3.38 and 3.38 GiB after 1,999, 3,489, 4,045 and 4,049 tokens, 3.97 while starting (its kernels were compiled already; the starts in the table compiled some).
On the lists of the processors lay another 0.12 GiB while serving and 0.5 to 1.2 while starting. No boot reported slots without memory. Its 11 answers are those of the first two short boots.

**What the GPU reads of the host's memory** in the parts that touch the row readers, by the code, and by the trace of this last boot (`results/stack/set-edge-trace`: 204 faults, all copies, no kernel's):

- `2693e80fe69`, `24d48b5f7b5`, `2e60a375081`, `33b759ab50a`: nothing. They change buffers that only the processor and the drive use. The GPU reads the rows from `HostRows`, which is locked and registered, or from `cudaHostAlloc`.
- `569d197ceb2` lent registered memory that was not locked. `885e56d5ffc` locks it, and `5f0cf60cd6d` takes the registration back first. The first of them must not run alone. At all 13 looks while the lent memory was in use it was locked.
- `91605afb339`: no fault on its file in the two traced boots that had it. `2056028d769`: display memory, which is the GPU's own.

**Were pages of `HostRows` aged or paged out in the boots before the repair?** Not seen directly. The engine's container may not swap, and in such a container no page was aged and no word was wrong in 8,313 rounds (see below).

**Raw files:** `results/stack`, one folder a boot with the client's requests, hashes and counters, and the lowest memory. `python3 ../2026-12-28-memory-for-experts/compare.py results/stack base-2,base-3,set-1,set-2` gives the table again.
`node.log` says of `set-edge` that five answers differ from `base-1`: that boot had no such prompts. Against `base-0` and `set-0`, which had them, all 11 are the same.

**Tests:** 109 files against `bc9c20312fd`: 108 ran, 6,870 tests passed, 7 skipped, and nothing fails only with this work. Two failures are in the base too: `test_prefill_memory_decoupling.py` cannot be imported, and one test of the pruned Engram tables hands over a wrong number of offsets.
`test_display_carveout.py` failed once beside other containers and passed alone. `tests/kernels/quantization/test_deepseek_v41_tilelang_linear.py` was stopped after 128 tests without a failure, to let the boots start; this work changes none of the code it covers.

## The same parts on candidate-91 alone

`exp/2026-12-29-freed-memory-for-candidate-91` starts at candidate-91 r15 (`ae5f6e51511`) and has one commit a part, each with its later repairs, so that each can be judged for other shapes. All lines that it adds to or takes from
`packages/spark_ds41` are the ones that `bc9c20312fd` and `dc0597a3b74` differ by. It needs nothing from the combined one-Spark branch.

| commit | part | from | needs |
|---|---|---|---|
| `86b528cda69` | Stage a large step's cache rows in the early buffers of the row reader | 33b759ab50a | nothing |
| `7f937043ae7` | Share the row reader's buffers between its rings | 2693e80fe69 | nothing |
| `782822d1ed9` | Share the row readers' buffers for large steps | 24d48b5f7b5 | the first |
| `bd1c5dc6d5c` | Read at most 16 KiB of rows at once, for a quarter of the buffers | 2e60a375081 | nothing |
| `c97c9c5801c` | Give back the bytes that packing the vocabulary tables frees | 3326464c1ab | nothing |
| `b0572a1e1b5` | Keep the drafter's token table in the display memory whenever it has room | 2056028d769 | nothing |
| `1a7d252b95b` | Capture one set of secondary graphs on one Spark | 95149fb7766 | nothing |
| `1cbb32db427` | Keep the host's copies of loaded GPU programs in a file on one Spark | 91605afb339 | nothing |
| `4b2632b97a7` | Lock and register ordinary memory that kernels read: one helper | helper of 885e56d5ffc | the helper |
| `27133b55299` | One Spark: memory only for the rows of the position tables that are in use | ca44cd5547e d745fdb0a51 885e56d5ffc 5f0cf60cd6d | the helper and the shared buffers (the first and third) |
| `2dadb30a48f` | One Spark: lend the row readers' host memory to the experts between long prompts | 569d197ceb2 885e56d5ffc | nothing |

Two more commits follow this record: the slots, and the tokenizers' patch with its lock.

**Slots there: 5,781, 563 of them for prompts.** This is the number computed from the boots with candidate-91 r13: 5,836 less the 55 of the token rows. The combined branch has 5,816, because short boots there showed room for 35 more. The KV cache (2.56 GiB)
and the prompt settings are the same in both profiles today; what differs is the head (its two halves against a 4-bit copy) and the kernels.

**One boot with 5,781 slots confirms the number** (`48d4f7a4829`, on r16 with `16c1ccecd16`; dgx4, 2026-12-29, 02:18 UTC; `results/candidate-91/freed-1`). It started at the first try, and that start compiled its 625 kernels
beside the loaded model. Its 11 answers equal those of the combined branch. No slots stayed without memory.

| lowest MemAvailable, GiB | candidate-91 with this work, 5,781 | must stay |
|---|---:|---:|
| new prompt of 1,999 tokens | 4.15 | 2.71 |
| of 3,489 | 3.90 | 2.71 |
| of 4,045 and 4,049 | 3.81 | 2.71 |
| prompts of about 138,000 | 4.39 | 2.71 |
| while starting | 3.60, with 1.6 on the processors' lists | 3.3 |

**Joined with the proven branch** (`5476c4f6747`: candidate-91 r17, the proven changes, the display's reserve and this work; dgx4, 2026-12-29, 02:50 to 03:00 UTC; one boot; `results/candidate-91/joined-1`). It started at the first try in 112 s.
All 41 answers equal recorded ones: 36 those of `base-2`, five long prompts those of `set-edge`. Lowest MemAvailable: 4.69 GiB while starting, because the changes to the processors' lists and the reserve (1,960 MiB of weights) are in it, and
3.76 GiB while serving, at 4,049 tokens. The kernels were not in the start's index and went through the compile processes, but their binaries were in the cache; a start with an empty cache is not tried.

| | tokens a second | first token, s | against `cf5b716ca9b`, the proven branch without this work: tokens a second, first token |
|---|---:|---:|---:|
| prose, one request | 19.70 | 1.48 | +0.6%, -2.9% |
| code, one request | 23.88 | 1.34 | +0.8%, -3.8% |
| prose, four requests | 31.26 | 2.82 | +1.6%, -2.0% |
| code, four requests | 33.63 | 2.88 | +3.2%, -2.8% |

That comparison is one boot against one on another node (dgx1, 5,640 slots, boot 1 of `first-boot.sh`), so its size is not proven. The prompt of 41,227 tokens took 22.3 s to its first token, 19.9 in `set-edge`. There two prompts of 138,000 tokens
had gone before, here it was the first long one after the start. Not explained; the boot of `exp/2026-12-29-prompt-scores-in-pieces` sends it in both places.

The speed of this work alone on candidate-91 is not measured.

**Were the idle reads alive in the timed boots?** Both arms of the comparison above contain `5aff3c52cf7`, whose fault can end the thread that reads experts in idle times ("io_uring_submit failed: File exists"). It did not happen here: in
all five timed boots the pauses before the later groups read 8.5 to 11.8 GB each (`gb_idle`), up to the last prompt 11.5 minutes after the first request, and none of the engine logs has the line. Candidate-91 does not contain that commit.

## Host memory that kernels read: a hang and wrong words

All of this was found and measured on dgx3: kernel 7.0.0-1027-nvidia-64k (64 KiB pages), driver 580.196.07, on 2026-12-28 between 22:00 and midnight UTC.
The GPU of GB10 reads memory that CUDA did not allocate, and memory that is only registered with `cudaHostRegister`, through the page table of the process.

**The hang.** The first request of slots-1 stood still for 19 s: the GPU read rows of the token table in a mapped file (493b8aaeda6) that were not mapped yet.
`unmapped_page_loop.cu` shows it with one page and none of our code. A kernel reads a page of a file or of shared memory whose entry is missing; the driver maps it, all 192 entries looked at during
a hang were valid and marked as used, and the GPU faults on, about 65,000 times a second for one page, until something flushes the translations of the process. One `fork()` did with 1 and 32 pages,
memory compaction ended the traced one. Private memory does not hang (at most 21 ms, also after paging out). Registering does not protect a file or shared memory from it.

**The wrong words.** A kernel that reads private memory while the kernel pages it out, or has cleared the entries' used marks, sometimes gets a word from the first 4 KiB of the same 64 KiB page, at
the same offset within 4 KiB. The CPU sees the right word. `wrong_words.cu`, 256 MiB, four reads of every word a round:

| Memory | Left alone | Marks cleared (`MADV_COLD`) | Ageing by the kernel, container with swap | The same, without swap |
|---|---:|---:|---:|---:|
| private | 0 of 605 | 20 of 399 | 17 of 1,444 | |
| private, `cudaHostRegister` flag 2, as SparkNet takes it | 0 of 756 | 34 of 200 | 66 of 7,215 | 0 of 8,313 (control beside it: 7 of 8,290) |
| private, `mlock`, then registered | | refused by `madvise` | **0 of 6,194** | |
| private, `mlock` alone | | refused by `madvise` | 0 of 2,092 | |
| `cudaHostAlloc` | 0 of 669 | 0 of 835 | 0 of 2,380 | |

In one pair, locked and registered memory gave 0 of 4,110 and registered memory 52 of 3,994, at the same time in the same container. While memory was short, looks at `smaps` every 0.1 s found
unmarked pages in the registered range (180 of 1,010) and never in the locked one (0 of 1,306). Pages paged out by `madvise` gave 19 wrong rounds of 831 in private memory.

**Copies are right.** `wrong_copies.cu`: 0 wrong in 5,513,752 copies of 8 bytes to 64 MiB, in both directions, from and to private and registered memory, with marks cleared, pages paged out or never
touched before, during 15,746,672 page faults of the node. A copy from a mapped file can hang like a kernel's read; seen once on dgx1, for more than six minutes.

**What candidate-91 r13 does on one Spark.** A normal boot with every fault of the GPU on ordinary memory recorded (`trace.sh`): 60 lines of up to 2 MiB, 18 while starting and 42 during prompts, all of them
copies from the GPU into PyTorch's CPU memory, none a kernel's read. In serving that is `expert_slots/cache.py:5779`, the list of experts a prompt's chunk needs. No range of a file. Not covered: other shapes,
pictures, LoRA requests, and kernels that read memory which is there and marked, since that leaves no fault.

**Most likely cause of both.** `uvm_ats_faults.c`, line 564 of the driver: after a read fault the GPU's translations are flushed only where the host has 4 KiB pages. The comment above it says that the
GPU fetches an invalid entry again where pages are larger. `migrate_pageable_vma` in `uvm_migrate_pageable.c` returns early for memory that is not anonymous; the other path flushes.

- What fits: the endless faults with a valid entry, their end with a flush, no hang in private memory; that wrong words always come from piece 0 of the same page (`wrong_pieces.cu`), as from a
  translation of 4 KiB; that they come in whole requests of 256 bytes, seen by few cores for at most 17 us in the cases printed; and that more cores on a page at once give more of them: with 1, 8 and 32 blocks of 256 threads on a page 79, 255 and 457 wrong words a page
  in a first round and 55, 294 and 375 in a second one in reversed order, each with 1.9 to 2.0 million page faults.
- What does not decide: the piece touched first. After a first touch of piece 5 or 11 other pieces went wrong. Nothing here looks into the GPU, so the 4 KiB translation is inferred.
- The final proof would be a driver with the flush. CVE-2026-43486 is fixed in this kernel and is not the cause.

**Settings.** `uvm_ats_mode=0` for `nvidia_uvm`: no CUDA program starts ("initialization error" from the first call). `lru_gen/enabled` 1: 25 of 3,692 rounds wrong. `vm.swappiness` 0: not decided, its
control stayed at 0 too. A container that may not swap (`--memory-swap` equal to `--memory`, as `bin/spark` starts the engine) is not aged and stayed right.

**Speed** (`host_read_speed.cu`, GB/s, medians of 25):

| | 8 MiB first | 8 MiB again | 8 MiB scattered | 256 MiB first | 256 MiB again | 256 MiB scattered |
|---|---:|---:|---:|---:|---:|---:|
| registered | 149 | 1,990 | 225 | 166 | 167 | 166 |
| locked and registered | 200 | 1,970 | 224 | 166 | 170 | 167 |
| `cudaHostAlloc` | 215 | 254 | 179 | 261 | 263 | 245 |

**The rule.** A kernel may read host memory from `cudaHostAlloc`, or private memory that is locked and then registered (`lock_for_kernels` in `worker/mem_utils.py`). Never a mapped file, shared memory
or private memory that is only registered.

**On a group of Sparks.** `trace-node.sh OUTDIR SECONDS` records the same on one node beside an engine that somebody else starts and stops. Start it on every node of the group before the engine; `touch OUTDIR/stop`
ends it. It needs no change of the engine, its profile or its container, only sudo on the node and driver 580.196.07. It also lists what the driver pins for the GPU, so SparkNet's exchange region shows by its
address and size as "locked" or "NOT LOCKED". `summary.txt` ends with the number to look at: faults of kernels on memory that is not locked. Tried on dgx3 with `wrong_words`: 2,620 such lines for registered memory
with its marks cleared. Not run beside an engine yet.

**Who registers memory also takes the registration back before the memory goes.** CUDA keeps a registration after `munmap`. The next registration that touches the same addresses fails with
`cudaErrorHostMemoryAlreadyRegistered` (712). The unit tests found it: a second position table got the addresses of the first one. `PositionTable` now unregisters and unlocks what it registered when the table is
dropped, before its mapping goes; `HostRows` does so in `unmap_tail` and `close`.

Raw output: `results/host-memory/`.

**In the set:**

| Part | What the GPU read | Now |
|---|---|---|
| 493b8aaeda6, token rows | a mapped file | taken out (84e637e5e11); in memory it saves nothing. It paid for 55 slots |
| ca44cd5547e, position tables | a mapped file, later locked | private memory for the rows in use, filled from the file by the CPU, locked and registered (885e56d5ffc); the same memory |
| 569d197ceb2, rows of the Engram readers | private memory, partly locked | locked and registered, also the part that comes and goes with long prompts (885e56d5ffc) |

## Cluster shapes

The 11 parts that are in the set, each in commits of its own on this branch. **Acts on** is what the code does now. Every part was measured on one Spark only. Sizes marked * are arithmetic, not a measurement.

| part | commits | acts on | freed on one Spark, 64 KiB pages | two, three and four Sparks: what to expect, what to test |
|---|---|---|---|---|
| the row reader's large cache rows wait in its early buffers | `33b759ab50a` | all | 384 MiB until the first long prompt | its buffers hold a chunk's rows of the Spark's own columns: 28 MiB* each on four Sparks, not 192 |
| the row reader's rings share their buffers | `2693e80fe69` | all | 0.07 GiB | the same size |
| the readers share the early buffers for large steps | `24d48b5f7b5`, needs `33b759ab50a` | all | 192 MiB after the first long prompt | 28 MiB* on four Sparks |
| 16 KiB a read, not 64 | `2e60a375081` | all | 48 MiB | the same size; test the first token of long prompts, more reads are sent |
| one vocabulary for the API server's tokenizers | `60d6fab3aa6` (a vLLM patch) | all | 0.20 GiB in the server's processes | the same on the first Spark, nothing on the others |
| ends of the packed vocabulary tables | `3326464c1ab` | profiles with `display_carveout_weights` off: `tp4-ring`, the switched shapes from four Sparks | none: the tables lie in the display memory (0.62 GiB with 4 KiB pages) | **four Sparks: 395 MiB\*** on each, 316 of the token table, which every Spark holds whole, and 79 of its quarter of the head. Test a start: the tables are copied once while loading |
| the drafter's token table in the display memory | `2056028d769` | the same profiles | none | 0.03 GiB* |
| one set of secondary graphs | `95149fb7766` | one Spark | 0.21 GiB | needs its condition changed. Test the low-latency name and LoRA: their first step picks another graph |
| host copies of GPU programs in a file | `91605afb339` | one Spark with a slot folder | 0.83 GiB | **about as much on every Spark**, since each loads its own programs. Needs a folder on the drive and its condition changed. Test that the GPU reads no file: `trace-node.sh`, 0 of 344 faults on one Spark |
| rotary position tables: memory only for the rows in use | `ca44cd5547e`, `d745fdb0a51`, `885e56d5ffc`, `5f0cf60cd6d` | one Spark with a slot folder | 448 MiB | **the same 448 MiB on every Spark** that serves 1,048,576 tokens. Needs its condition changed. Test the time of a decode step: kernels read these rows from locked host memory then |
| the row readers' host memory lent | `569d197ceb2`, `885e56d5ffc` | profiles with `prefill_memory_slots`: one Spark | 0.62 GiB between long prompts | nothing: no other shape lends memory |

- **Where the memory goes on two to four Sparks:** into the KV cache by `kv_cache_memory_bytes`, a fixed number in every profile. Until that is raised, the parts only leave more memory free. On four Sparks the parts that act now
  give about 0.5 to 0.6 GiB* a Spark; with the program copies and the position tables it would be about 1.8 GiB*, a tenth of the 16.5 GiB there.
- **Which shapes the 5,816 slots are for:** one Spark with 64 KiB pages (`tp1`) only. `tp1-4k` has its own number (5,472) and was not measured with this set. Three Sparks and more hold every expert and have no slots.
- **Two Sparks** have slots too, 10,240 on each for the 15,360 half experts of the model's layers, but none of the freed memory reaches them today: their profiles name a fixed number. By arithmetic, not measured:
  - the parts that act there now free about 0.3 to 0.6 GiB\* a Spark; with the conditions of the program copies, the position tables and the graphs changed it is about 1.8 to 2.1 GiB\*;
  - a slot takes half as much there, about 8.7 MiB, so that is 210 to 240 more slots\* a Spark, 2%;
  - each is worth less than on one Spark, because two thirds of the experts are in memory already: a step of one answer misses 14 to 15 there in replays, against 23 here. How much less, a replay with more slots has to tell first.
- **How to test a shape:** one boot without and one with the parts; `breakdown.py` and the lowest `MemAvailable` while starting, after a long prompt and at prompts just under 4,096 tokens. Then two boots each with the larger cache.
- **Taken out:** token rows from the checkpoint file (`493b8aaeda6`, out by `84e637e5e11`). Kernels read a mapped file there, which can hang with 64 KiB pages.

## Tries without a result

- 21:03 UTC: a boot with 5,706 slots, stopped after two minutes. `size_slots.py` had taken the launcher's own use of nearly all free memory, before the engine exists, for the lowest point of the start.
  It leaves about 4.5 GiB in every boot, however many slots follow. The tool looks at the time from the engine's first line now.

## Commands

On the node, whose hold names `memory for experts`:

    main=~/projects/spark-ds41f; work=~/one-spark-gains; mkdir -p $work
    git -C $main fetch origin exp/2026-12-28-one-spark-gains-64k exp/2026-12-28-memory-for-experts
    [[ -d $work/repo ]] || git clone --shared --no-checkout $main $work/repo
    git -C $work/repo remote set-url origin "$(git -C $main remote get-url origin)"
    git -C $work/repo checkout --detach COMMIT && cp $work/repo/experiments/2026-12-28-one-spark-gains/node.sh $work/
    setsid -f bash $work/node.sh all > $work/node.txt 2>&1 < /dev/null

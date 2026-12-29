# Page-size and context profiles

How the engine uses a Spark's memory, and what can go wrong with it, is in
[memory-management.md](memory-management.md).

The serving image and model arithmetic are identical in every shape of the
recipe (`config/cluster.json`). Each shape records its required running
kernel; launch refuses a mismatch. `tp4-ring` (the default shape) serves a
four-node switchless ring at `1,048,576` context with `32` concurrent sequences
and a `16.5 GiB`/rank KV pool holding `17` full `1M` contexts at once
([KV capacity](#kv-capacity)).

| Shape | CPU pages | Sequences | KV allocation per rank | Per-request token limit |
| --- | ---: | ---: | ---: | ---: |
| `tp1` (single Spark, NVMe expert pool) | 64 KiB, memory-saver enabled | 4 | 3.0 GiB | 262,144 |
| `tp2-direct`, `tp2-switched` (NVMe expert pool) | 64 KiB, memory-saver enabled | 4 | 3.0 GiB | 262,144 |
| `tp3-triangle-4k` | 4 KiB | 8 | 2.2 GiB | 262,144 |
| `tp3-triangle`, `tp3-switched` | 64 KiB, memory-saver enabled | 16 | 4.91 GiB | 1,048,576 |
| `tp4-ring`, `tp4-switched` | 64 KiB, memory-saver enabled | 32 | 16.5 GiB | 1,048,576 |
| `tp5-switched` | 64 KiB, memory-saver enabled | 32 | 24.0 GiB | 1,048,576 |
| `tp6-switched` (device Engram) | 64 KiB, memory-saver enabled | 32 | 9.5 GiB | 1,048,576 |
| `tp7-switched` (device Engram) | 64 KiB, memory-saver enabled | 32 | 16.0 GiB | 1,048,576 |
| `tp8-switched` (device Engram) | 64 KiB, memory-saver enabled | 32 | 25.5 GiB | 1,048,576 |

**Externally reported, not qualified here:** an external site served `tp4-ring` at
its earlier `10.5 GiB` / `16`-sequence sizing on DGX OS 7.5.0's stock 4 KiB kernel (`6.17.0-1032-nvidia`) without
the memory saver, keeping 18-21 GiB of MemAvailable per node through a 993K-token prefill
([receipt](../experiments/2026-10-17-site-tp4-4k-1017/README.md): one boot, the
site's own battery rather than `bin/spark bench`, no soak). The qualified
`tp4-ring` row above (`32` sequences, `16.5 GiB` KV/rank on the 64 KiB kernel) is unchanged.

The limit includes prompt and generated tokens. On `tp3-triangle` (`16` sequences admitted;
`8` on `tp3-triangle-4k`),
the token limit does not promise sixteen simultaneous full-length contexts. `tp3-triangle`'s
pool holds five full 1,048,576-token contexts at once at its 6,144-token budget,
or all sixteen sequences at up to 335,360 tokens each (`8 x 682,240` prior to `spark-ds41f-1126`; since r6x, whose expert scale codes
freed the memory; r6v's 3.5 GiB pool held seven full 524,288-token contexts).
spark-ds41f-1025's startup line reports 4,009,281 KV tokens, 3.82 contexts at 8,192 (4,354,971,
4.15 at 6,144; spark-ds41f-1022
at 4,096: 4,765,898, 4.55; r6v: 2,845,543, 5.43): it charges every request a prompt's chunks
in flight ([KV capacity](#kv-capacity)). dgx1's 5 GiB startup guard bounds the pool: 5.875
GiB ended below it at graph capture (experiments/2026-10-19-r6x-tp3-1m).

For simultaneous long-context admission checks, use
`bench --admission-tokens 500000 --admission-output-tokens 4096 --admission-force-length`.
The forced output budget keeps early requests active while later requests
prefill. With the usual 256-token replies, an early request can finish before
all four long prompts are admitted, leaving the overlap check inconclusive.
The report records the output budget and whether generation was forced.

The 64 KiB allocation spends 1.3 GiB of the previously measured 1.78–1.86 GiB
memory gain, retaining 0.48–0.56 GiB for additional workspace and variation.
The checkpoint's native limit is 1,048,576 tokens. Since r6x this profile serves the
full range without changing RoPE; a cold 1,000,000-token prefill completes with dgx1 at
5.93 GiB available, above its 3 GiB steady guard.

Select the variant with `bin/spark site shape tp3-triangle-4k --apply` or
`tp3-triangle` (the 64 KiB shape, also the normal GRUB boot default on all
three nodes). Both are entries of the one recipe: `tp3-triangle-4k` extends
`tp3-triangle` with its kernel and sizing only, so nothing else can drift.

## KV capacity

Each rank's pool is a number of 227,840-byte blocks: one block holds 256 tokens of the
compressed caches (the latents and indexer keys of layers 2, 8, 14 and 20), or three
layers' 128-token sliding windows. A request at the 1,048,576-token limit holds 4,142
blocks: 4,096 of compressed caches, three in each of the 15 window groups (the window, the
decode rows of the two steps in flight and the drafter's lookahead) and one of compressor
states. The prompt being filled also holds, in every window group, its chunk in flight and
its next chunk. The pool needs that once, not for every request. Each shape as the recipe
sizes it:

| Shape | Batched tokens | Pool blocks | Full-length contexts at once | All sequences at once | Startup line (`spark-ds41f-1209`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tp4-ring`, `tp4-switched` | 16,384 | 77,759 | 17 (17.86) | 32 x 579,840 tokens | 18,711,942 tokens (17.85x) |
| `tp5-switched` | 32,768 | 113,104 | 25 (25.46) | 32 x 831,744 tokens | 26,687,154 tokens (25.45x) |
| `tp6-switched` | 24,576 | 44,770 | 9 (9.43) | 32 x 300,544 tokens | 9,875,037 tokens (9.42x) |
| `tp7-switched` | 32,768 | 75,403 | 16 (16.36) | 32 x 530,176 tokens | 17,143,479 tokens (16.35x) |
| `tp8-switched` | 32,768 | 120,173 | 27 (27.17) | 32 x 888,320 tokens | 28,476,609 tokens (27.16x) |
| `tp3-triangle`, `tp3-switched` | 6,144 | 23,121 | 5 (5.24) | 16 x 335,360 tokens | 5,488,353 tokens (5.23x) |
| `tp3-triangle-4k` (262,144 tokens) | 4,096 | 10,367 | 8 (8.80) | 8 x 262,144 tokens | 2,304,107 tokens (8.79x) |
| `tp2-direct`, `tp2-switched`, `tp1` (262,144 tokens) | 8,192 | 14,138 | 11 (11.43) | 4 x 262,144 tokens | 2,992,620 tokens (11.42x) |

History: through `spark-ds41f-1107`, `tp4-ring` served `16` sequences with a `10.5 GiB` pool
(`49,483` blocks, `11` full `1M` contexts, `11,554,122` startup tokens); `spark-ds41f-1120`
expanded `TP4..TP8` to `32` sequences (`16.5 GiB` on `tp4-*`), `spark-ds41f-1126` raised
`tp3-triangle` to `16` sequences and added `pp2-tp2-ring` (`24.0 GiB`), and `spark-ds41f-1209`
sized `tp1` and `tp2-*` at `3.0 GiB` KV alongside the unified `GlobalExpertSlotPool`.
Earlier, spark-ds41f-1025 served the triangle at 8,192 (5 full contexts, 5.12; 8 x 666,880
tokens; startup line 4,009,281 tokens, 3.82x). The budgets served through spark-ds41f-1022:

| Shape | Batched tokens | Full-length contexts at once | All sequences at once | spark-ds41f-1022's startup line |
| --- | ---: | ---: | ---: | ---: |
| `tp4-ring` | 8,192 | 11 (11.49) | 16 x 749,568 tokens | 8,580,566 tokens (8.18x) |
| `tp3-triangle` | 4,096 | 5 (5.35) | 8 x 697,600 tokens | 4,765,898 tokens (4.55x) |

In a build with `spark_ds41/model/shared_window.py` the window groups take turns with one
set of blocks for the chunk that is being read: a row of a window cache is read by its own layer while the chunk runs
through it, and later only near the chunk's end, the prompt's end and the prefix cache's
retention points. The prompt being filled then holds
352 window blocks for 4,320 on `tp4-ring`, 719 for 3,600 on `tp3-triangle` and 531 for 3,840
on `tp2-direct`, and one Spark runs the full context in 5,040 blocks for 12,076.
`scripts/kv_capacity.py --shared-windows` prints the figures for any recipe. A pool that
small keeps fewer ended conversations, so with KV offload the last blocks of every finished
request's prompt and answer, about 7 MB, also go to the drive, and its next turn reads them
back (`spark_ds41/kv_offload/ends.py`,
[experiment](../experiments/2026-12-28-shared-kv-blocks/README.md)).

The startup line ("GPU KV cache size", "Maximum concurrency") through spark-ds41f-1025
charges every request the prompt's two chunks, as if every request prefilled at once, so a
larger prefill budget lowered it (the ring's 8.18 at 8,192 became 6.21 at 16,384) although
the ring holds 11 at either budget: the budget costs the prompt in flight 0.46 of a
context's blocks, and no other request anything. vLLM 0491, in the next candidate, makes
the line charge them once (the last column, which also counts 0492's one retained token in
the three window groups holding a drafter layer). For any recipe or budget,
`scripts/kv_capacity.py [--shape tp4-ring] [--max-num-batched-tokens N]` prints these
figures. The derivation, when two chunks are in flight and the admission check are in
[experiments/2026-10-25-kv-capacity](../experiments/2026-10-25-kv-capacity/README.md).

## Install memory-saver

Reserve the cluster through `scripts/lab.py window open`, then stop all ranks
with `bin/spark --cluster-config <profile> cluster stop --remove --apply --parallel`. From the same clean,
published deployment checkout on each node, run:

```sh
scripts/install-memory-saver
```

The script clones the revision pinned in `config/kernel-trial.json`, checks the
existing fleet signing identity, registers only the build inputs, and builds
and installs the DKMS module for the 64 KiB kernel pinned for the node's NVIDIA
driver ([setup.md](setup.md#2-kernel-64-kib-profiles)). It removes an older
memory-saver registration first (its hook restores the stock UVM and its source
stays in `/usr/src`), and refuses a dirty source checkout or an existing source
directory for the new version rather than overwriting them. It preserves
the system's DKMS signing configuration and stock NVIDIA RM. Inspect the key
paths printed by DKMS; they must be the enrolled fleet key already configured
for fan-control. Kernel prerequisites and both swap files must already be
prepared. Detailed independent setup/removal instructions are in
[memory-saver](https://github.com/christopherowen/dgx-spark-memory-saver).

Boot each node into that kernel (`7.0.0-1027-nvidia-64k` on our nodes), using the documented
[one-shot boot procedure](../experiments/2026-10-02-kernel-64k/boot-test/README.md).
Keep serving stopped until every node has 65,536-byte pages, the expected loaded
UVM source identity and `uvm_pack_sysmem_leaf_tables=Y`. Run CUDA validation on
each node before launching the distributed service.

## Doctor and launch checks

`doctor --live` inventories the DKMS registration, selected candidate module,
signature, loaded UVM source identity and packing parameter without loading a
module or initializing CUDA. A missing candidate installation warns even on
the 4 KiB profile; corrective instructions are printed separately. The 64 KiB
profile requires a matching installed and loaded memory-saver module. These
requirements also run before any serving container is launched.

```sh
bin/spark --cluster-config config/cluster.json --shape tp3-triangle doctor --live
bin/spark --cluster-config config/cluster.json --shape tp3-triangle cluster start --apply
```

Before starting, doctor naturally reports absent containers when the service
is stopped. Kernel/module issues must be resolved before launch. The startup
and steady memory guards remain at 5 GiB and 3 GiB respectively.

## Return to the 4 KiB profile

Stop all ranks, select the retained `7.0.0-1027-nvidia` GRUB entry on every
node and reboot. Verify 4,096-byte pages and stock UVM, then start using
the `tp3-triangle-4k` shape. The page-aware memory service selects
the matching swap file and host policy. A 64 KiB DKMS installation can remain
staged: it is excluded from the 4 KiB kernel. Permanent rollback also selects
the 4 KiB production configuration and `config/kernel-trial.json` default through
a published commit, then applies that GRUB default on every node.

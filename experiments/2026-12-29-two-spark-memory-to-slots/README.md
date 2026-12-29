# Two Sparks: memory that one Spark already frees becomes expert slots

**Status, 29 December, 08:35 UTC: unfinished; how to go on is in `HANDOFF.md`.** Written; **nothing measured yet.** All sizes below are arithmetic or one Spark's figures unless they say otherwise. Open: unit tests in the image, the boots.

- **Base:** `691166b5d36`, rounds four to six for candidate-91; candidate-91 r19 (`60eac444d41`), which holds it, is merged. **Branch:** `exp/2026-12-29-two-spark-memory-to-slots`, one commit for each part.
- **Why:** two Sparks hold 10,240 of their 15,360 half experts and read the others from the drive. Four ways to free memory acted on one Spark only.
- **Why they were limited to it:** the comments and records give one reason, that the memory was worth more there. None names a fault.
- **No new setting.** The condition is `ExpertOffloadConfig.reads_into_slots`: expert offload is on and has a folder on the drive.

## The parts

| Part | Commit | Frees on each of two Sparks | Slots of 8.51 MiB |
|---|---|---:|---:|
| 1. Position tables: memory only for the rows in use | `6ab7eff37a6` | 448 MiB: 512 less the 64 that stay locked | 52 |
| 2. The host's copies of the GPU programs in a file | `367db59a921` | about 0.83 GiB, one Spark's figure | about 95 |
| 3. LoRA batches use the graphs that hold both kinds | `6e70bcac28d` | about 0.1 GiB, 12 of 52 captures | about 9 |
| 4. KV pool of 10,829 blocks instead of 14,138 | `e9dc1ccddf2` | 719 MiB | 84 |
| 5. Memory that was free all along, below | the commit after r19's merge | 3.5 of at least 7.31 GiB | 420 |

The four parts are 240 slots, 10,480 instead of 10,240. With the fifth it is **10,900**.

### What each one needs on two Sparks

- **1. Position tables.** Both ranks hold the whole table and lock the same rows, those of the step's batch. A row that is not locked has no memory, and a read of it is a fault of the GPU. Two Sparks split long prompts and pad them, which one Spark never does, so this was
  checked first: every split path passes `positions[start : start + real]`, real rows only.
- **2. Program copies.** Every rank loads its own programs and moves its own copies.
- **3. Graphs.** One Spark has one set for GLP, low-latency and LoRA batches. **That would cost speed on two:** with LoRA kernels a step gives up the direct way over the network for the attention output, one overlap in the attention's projection and part of the split of long prompts.
  A GLP or low-latency batch would pay for a LoRA it does not use. The other way round nothing changes the path, so only LoRA batches move, and two of three sets remain.
- **4. KV pool.** 3,309 blocks only held the second copy of a prompt's window rows, which the shared window blocks (`ccae1396575`) no longer need. The smaller pool holds the same conversations: 2.49 full contexts, or eight of 317,696 tokens (`tests/test_kv_capacity.py`).
- **The ranks agree on the slot count,** because it is one number in the profile. dgx1 has the API server and the screen and decides how large it can be.
- **Not lifted:** reading experts in idle times (`worker/mixin.py`) stays with one Spark. Both ranks must hold the same experts there.

## Memory that is free without any of this

The pair's boots of 29 December left at least 7.31 GiB available on dgx1 and 9.23 on dgx2, start included (`plan-1`, `263b46c2805`, `exp/2026-12-29-two-spark-test-build`). So the four parts are the smaller half of what two Sparks can turn into slots.

- **420 more slots** take 3.5 GiB. By calculation about 3.8 GiB then stay on dgx1 in the same boot, and 5.7 on dgx2.
- **What that boot did not have:** a full context, and `/tokenize` of a million tokens, which left 0.35 GiB in the API server and up to 0.3 on its CPUs' lists (`exp/2026-12-29-api-memory-back`). With both about 3.1 GiB should stay on dgx1. These boots send both.
- **dgx1 decides,** since both ranks need the same number. dgx2 keeps about 1.9 GiB that no slot can use this way.

## Boots

Planned for the afternoon of 29 December on dgx1 and dgx2, about 20 minutes each: `base-1 pairs-1 slots-1 slots-2 pairs-2 base-2`. Pair eviction for two Sparks shares the base; its result is in the record of its own branch.

- `base`: candidate-91 r19 as it is, 10,240 slots.
- `slots`: everything of this branch, 10,900 slots. The four parts get no pair of their own; what each one frees is read from the logs.
- `pairs`: `6f0afd828c3` of `exp/2026-12-29-pair-eviction-for-candidate-91`, which also counts the pairs after the launch. The sizes of `base`. Its branch does not hold r19, which adds no code of the package. In `pairs-2` only `client.py` runs.

    ssh dgx1 python3 - take END < hold.py    # and dgx2: the window's hold, only if there is none and nobody asks for a node
    setup.sh COMMIT                          # on dgx1, both checkouts; starts nothing
    window.sh COMMIT END                     # in that checkout: every boot with boot.sh, looks at holds and requests before each, releases the holds

`client.py` of the pair's window gives decode and first tokens, with four groups of short questions. `after.py` then sends the three other names of the model, three `/tokenize` of a million tokens, a full context, ten prompts of 366 to 4,050 tokens and two long ones.

- The nodes were restarted on 29 December after the figures above were taken. So `slots` starts only if `base-1` left enough memory on both nodes (`room.py`), and the window ends if a node restarts between two boots.
- `window.sh` was tried on `storage` with stand-ins for `ssh`, `docker` and the boot: all six boots, too little memory, a failed boot, a request from others, no hold and a foreign one.

**Rules, written before the first boot:**

1. It goes in if all answers are the same as in `base`, and decode or first tokens gain in both boots with nothing slower beyond the spread.
2. The lowest available memory stays above 2.6 GiB on both nodes, while starting and with the full context.
3. An `ultra` answer (LoRA) must not be slower beyond the spread; else part 3 comes out.
4. The slot count is set from the lowest value of the two boots with the change, not from this page.

## Cluster shapes

- **Acts on:** `tp2-direct` and `tp2-switched`. On one Spark parts 1 to 3 do what they did.
- **Measured on:** nothing yet. `tp2-switched` has the same sizes and the same code but for the network; no pair on a switch is here to test it.
- **Three Sparks and more** hold every expert in memory and have no slots; nothing changes there.
- **`tp3-triangle-4k`, if it were extended, by calculation:** about 1.0 GiB more headroom on each Spark. About 0.83 GiB from the program copies, 138 MiB from 637 blocks of the KV pool, 64 MiB from the position tables, since it serves 262,144 tokens and not a million. Nothing from the
  graphs: it has neither GLP nor LoRA. It would need a folder on the drive. Not changed.

## Results of the six-boot two-Spark window on dgx1 and dgx2 (29 December)

Six fresh boots (`base-1`, `pairs-1`, `slots-1`, `slots-2`, `pairs-2`, `base-2`, `results/compare.txt`) against candidate-91 r20 (`a4c9f246de4`). Every boot produced `109 of 109` identical greedy answers and `4 of 4` identical repeat answers after the end-of-boot memory and LoRA stress checks.

- **`memory-savers-two-sparks` (`slots`, 10,900 slots/rank, +660):**
  - Decode: `+2.3%` (`one prose`), `+2.6%` (`one code`), `+2.8%` (`four prose`), `+3.5%` (`four code`), `+4.9%` (`eight`), `+8.4%` (`mix`), `+2.0%` (`again prose`), `+2.4%` (`again code`) — both `slots` boots beat both `base` boots in every group.
  - First token: `-24.1%` (`one prose`), `-25.2%` (`one code`), `-16.8%` (`four prose`), `-15.3%` (`four code`), `-15.1%` (`eight`), `-12.8%` (`mix`), `-15.4%` (`short`), `-15.7%` (`300`), `-14.5%` (`1,500`), `-12.4%` (`4,000`), `-6.1%` (`16,000`), `-4.3%` (`40,000`), `-2.3%` (`100,000`), `-16.2%` (`again prose`), `-12.3%` (`again code`).
  - Memory floor (`results/slots-1/after.txt`, `results/slots-2/after.txt`): steady serving `>= 4.5 GiB` on dgx1 (connected screen) and `>= 6.5 GiB` on dgx2; across the full 1M context, rising prompt lengths, three 1M `/tokenize` counts, and `TinyERC5` `ultra` LoRA requests, `MemAvailable` stayed `>= 3,331 MiB` (`3.25 GiB`, above the `2.6 GiB` floor) on dgx1 and `>= 5,839 MiB` (`5.70 GiB`) on dgx2, with `0` NaN/sink quarantines.
- **`pair-eviction-two` (`pairs`, with `pair-counts-after-launch`):**
  - Decode: `+0.4%` (`one prose`), `+1.0%` (`one code`), `+2.1%` (`four prose`), `+4.9%` (`four code`), `+3.2%` (`eight`), `+3.6%` (`mix`), `+1.0%` (`again prose`), `+2.1%` (`again code`).
  - First token: `-31.5%` (`short`), `-11.9%` (`one code`), `-3.5%` to `-6.7%` (`300..4,000`), `-2.4%` (`16,000`); known regression `+14.6%` on `four prose` (`0.816/0.817 s` vs `0.712/0.713 s`).

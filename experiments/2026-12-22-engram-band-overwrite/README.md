# Engram overwrites the experts' bands above 768 tokens

**Status: not built, not run on a GPU.** Base commit: `a387eedfabc` (`exp/2026-12-22-candidate-88-performance`).

**One variable:** when an Engram layer reads the previous layer's MoE output. It was after Engram's first collective; now it is before.

## Fault

At eight nodes, candidate-88 returns wrong text for any prefill step above 768 tokens. With the banded exchange off, the same prompts are answered correctly.

Above 768 rows a step (`DECODE_1BIT_MAX_ROWS`), the MoE output is exchanged in ten column bands, which stay in DirectMesh's exchange arena until the next layer adds them up. The layers after 0 and 13 are the Engram layers, 1 and 14. With the table in memory (`engram_on_disk: false`: six, seven and eight nodes), an Engram layer did this:

1. All-reduce of its rows, `[T, 6144]` BF16. Above 341 tokens this passes the 4 MiB one-shot limit and is staged in the exchange arena.
2. Projection.
3. Sum of the bands.
4. Row exchange of the projection, staged in the exchange arena too when it goes over the mesh.

DirectMesh alternates between two halves of the arena, but the bands always start in the first. From the offsets in `mesh.py`, eight nodes, 800 MiB, 1,024 to 8,192 tokens:

| Half the all-reduce starts in | Bands it overwrites before step 3 | Bands the row exchange can overwrite |
|---|---:|---:|
| First | 100%, by this node's own staging | 0% |
| Second | 0% | 57%, by a node that is ahead |

Above about 8,500 tokens the all-reduce takes two or more chunks, so it uses both halves in every step. Which half a given step starts in was not traced.

Four nodes are not affected: the table is on disk, and its rows are exchanged behind the previous layer's attention, before the bands exist.

Release 1221 runs these steps in the same order. No answer check of it at six to eight nodes was found.

## Change

`Engram.forward` calls `SPRows.release_bands` before its first collective, unless its rows were fetched early. It adds up the bands, then runs a zero-byte exchange. A node's signal is sent after its sum, so no node starts the all-reduce before every node has read its bands.

The sum is the one step 3 already did, so the arithmetic does not change.

**Cost:** the last band is no longer hidden behind the projection, and there is one empty exchange, at two layers a step. Neither has been timed.

## Arms

| Arm | Build | If this is the cause |
|---|---|---|
| Base | `a387eedfabc` | Wrong above 768 tokens |
| Bands off before Engram | Base with `bands-off-before-engram.patch`: layers 0 and 13 use the unbanded exchange, every other layer keeps bands | Correct |
| Fix | This branch | Correct |

The patch is for this experiment only. If the middle arm still answers wrongly, there is another fault in the banded path and the fix is not enough.

## Run

On `tp8-switched`, two boots an arm, with the server otherwise idle:

```bash
python3 experiments/2026-12-22-engram-band-overwrite/check.py --model MODEL --out experiments/2026-12-22-engram-band-overwrite/runs/ARM-BOOT.json
```

It asks for an access code placed in the middle of cold prompts of 400 to 32,000 tokens, alone, and of 8, 16 and 32 identical prompts of 150 tokens together. Exit 0: every answer is correct. Exit 1: wrong answers above 768 tokens. Exit 2: wrong answers at 768 tokens or fewer, which this fault cannot cause.

It also prints how far the first token's log-probability differs between identical prompts. That does not decide pass or fail: the split seen at 32 streams with bands off is a separate fault, and this branch does not address it.

Then compare `prefill` and the 16 and 32 stream points with the base's banded-off runs, to see what the fix costs or gains.

## Checks so far

- The real bodies of `Engram.forward`, `project_exchange_rows` and `release_bands`, run with stand-ins for torch and the kernels: before the change the all-reduce comes before the bands are read at six and eight nodes; after it, the sum and the signal come first. Four nodes with early rows run the same steps as before.
- `check.py` against a stand-in server: exit 0, 1 and 2 in the three cases.
- `test_engram_takes_the_bands_before_its_collectives_reuse_their_memory` in `test_deepseek_v4_1_sp_prefill.py` needs torch and has not been run.

# Boot of round four: memory with prompt scores and a full context

Status: scripts tried against a stand-in server; the boot is to come. Base: `exp/2026-12-29-round-four` (its last commit is merged here before the boot).
Branch: `exp/2026-12-29-round-four-boot`. It changes no engine code: this folder, and `KV_BYTES` in `../2026-12-28-one-spark-gains/node.sh`.

Shape: one Spark with 64 KiB pages, 5,869 expert slots, 563 of them for prompts, 1,148,313,600 bytes for the KV cache.

## What the boot has to show

1. **The lowest available memory.** The boot of the window blocks went down to 2.47 GiB with prompts after one of 1,046,941 tokens
   (`../2026-12-29-window-blocks-and-freed-memory`). The aim is 2.71 GiB; the memory guard stops the engine at 2.
2. **Who holds what is missing there.** With all slots back, 3.97 GiB were available before the 1,046,941 tokens and 2.96 after them. Position tables in use explain
   0.44 GiB. About 0.6 GiB went within 7 s while the server counted that text's tokens, before its prompt step began. So the client follows the anonymous memory of the
   API server, the engine and itself, and writes the memory of every process and of CUDA after each part. `full_chars.py` finds the text's length before the engine starts,
   so that the server sees the text for the first time in the request itself. At the end the server counts its tokens twice: does the loss grow again?
3. **Do prompts with scores level off?** Ten of 330 to 1,010 tokens, each longer than the one before. Without the pieces of 256 rows they would take about 3 GiB by calculation.
4. **How long the 563 lent slots stay without memory** after a long prompt; up to 107 s before `c1ec049de0b`.
5. **The prompt of 41,227 tokens** as the first long one after the start and again at the end, after 138,000 tokens. It took 22.3 s in one boot and 19.6 to 20.2 s in three.
6. The recorded answers, the scores of `freed-1` and the answer to the full context again, and the recorded next turns to the bit.

## Commands

On a node whose hold names HOLDER, from a checkout at `~/one-spark-gains/repo`, about 24 minutes:

    experiments/2026-12-29-round-four-boot/boot.sh HOLDER        # LIMIT_S=1200 leaves the next turns out

`client.py` tells the order of the requests, `compare.py` prints the points above. Results: `~/round-four/out`.

## Cluster shapes

- **Acts on:** the numbers are for one Spark. The scores in pieces act on all shapes.
- **Measured on:** nothing yet.

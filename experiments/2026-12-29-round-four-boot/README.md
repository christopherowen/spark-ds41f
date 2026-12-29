# Boot of round four: memory with prompt scores and a full context

**Status: passed.** Every answer is as recorded, prompts with scores level off, and the lowest available memory after a full context is 2.73 GiB on a node without a screen.
Base: `exp/2026-12-29-round-four`, package `d6743208faf`; booted as `ef5ac573a1f`.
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

## Before the boot: what a tokenizer leaves behind

`tokenizer_keeps.py` tokenizes 3.4 million characters (1,073,213 tokens) in a process of its own, without an engine. `results/tokenizer-keeps.txt`, on an x86-64 machine
with 4 KiB pages:

- The process has 117 MiB before, up to 590 while it works, and **keeps about 250 MiB more than before** when the result is gone. Doing it again adds next to nothing.
- `malloc_trim(0)` gives all but 26 MiB back in 30 to 40 ms. So nothing holds this memory: glibc keeps freed memory for later use.
- glibc has several such pools, two with the profile's `MALLOC_ARENA_MAX=2`, and the server tokenizes in several threads. Two pools would be about 0.5 GiB, near the
  0.6 GiB that went in the boot of the window blocks. The boot below shows less: 127 MiB stay in the API server after the prompt, 223 more after counting the text's tokens.

The server can call `malloc_trim` after a very long text. That is a change of its own and not in this boot.

## Commands

On a node whose hold names HOLDER, from a checkout at `~/one-spark-gains/repo`, about 24 minutes:

    experiments/2026-12-29-round-four-boot/boot.sh HOLDER        # LIMIT_S=1200 leaves the next turns out

`client.py` tells the order of the requests, `compare.py` prints the points above. Results: `~/round-four/out`, the small ones in `results/`.

## Results

`dgx4`, `7.0.0-1027-nvidia-64k`, no screen, 29 December 2026, 06:25 to 06:47 UTC. Memory is what Linux calls available, in brackets with the pages on the CPUs' free lists.
The memory guard counts without them.

**Answers.** 42 of 42 as recorded. The scores of 330, 560 and 800 tokens, both answers after 41,227 tokens and the one after 1,046,941 equal earlier boots; the scores after the full
context equal those before it (6 of 6); three recorded next turns are the same to the bit. No error, no failed read.

**Start.** 117 s, lowest 4.72 GiB (4.99).

**Memory while serving**, in the order of the requests, GiB:

| | Lowest | After the last one, with the lists |
|---|---:|---:|
| 36 recorded answers | 4.68 | |
| ten prompts with scores, 330 to 1,010 tokens | 4.09 (4.22) | 4.45 after the first, 4.40 after the ninth, 4.26 after the tenth |
| 41,227 tokens | 3.92 (4.08) | 4.58 |
| 1,046,941 tokens | 3.77 (3.91) | 3.94 |
| six prompts with scores again | 3.48 (3.61) | 3.77 after the first five, 3.62 after 1,010 tokens |
| 366 to 2,955 tokens | 3.18 (3.31) | 3.35 |
| 3,020 and 4,050 tokens | 2.95 (3.08) | 3.12 |
| 138,574 tokens | **2.73** (2.91) | 3.95 |
| 41,227 tokens again | 3.58 (3.85) | 3.95 |

- **Prompts with scores level off.** 41,227 tokens and more empty PyTorch's cache; that is why the level comes back after them.
- **The lowest point** is the start of a long prompt after many middle ones, when PyTorch's cache is full and the lent slots have not given their memory yet.

**Who holds the memory around the full context**, anonymous memory in MiB:

| | API server | Engine | Client | Available | With the lists |
|---|---:|---:|---:|---:|---:|
| before the prompt of 1,046,941 tokens | 1,043 | 2,186 | 54 | 4,315 | 4,648 |
| after its answer | 1,170 | 2,661 | 54 | 3,895 | 4,036 |
| before `/tokenize` of the same text | 1,174 | 2,648 | 55 | 3,884 | 4,050 |
| after it | 1,397 | 2,648 | 65 | 3,417 | 3,814 |
| after a second one | 1,402 | 2,648 | 66 | 3,421 | 3,806 |

- **The prompt** leaves 475 MiB in the engine and 127 in the server. The engine's part is the position tables: two new areas of 256 and 224 MiB, and 0.44 GiB more locked memory.
- **Counting the text's tokens** takes 467 MiB of the available memory: 223 stay in the server, about 230 lie on the CPUs' lists, 11 are the client's. This is the loss that was open
  in the boot of the window blocks, whose client counted the tokens before the prompt. Counting them again takes nothing more.

**Lent slots** have their memory back 0.03 s after a long prompt's first token. None was refused; before `c1ec049de0b` there were nine refusals, for up to 107 s.

**41,227 tokens:** 21.4 s to the first token as the first long prompt after the start, 19.2 s at the end. Only the first one is slow, as in earlier boots; why is open.

**Speed**, tokens a second and first token. One boot each, on two different nodes, so differences of 1 to 2% show nothing:

| | Window blocks, `dgx1` | Round four, `dgx4` |
|---|---:|---:|
| one request, prose | 19.95, 1.45 s | 20.16, 1.45 s |
| one request, code | 24.39, 1.31 s | 24.71, 1.32 s |
| four requests, prose | 31.87, 2.77 s | 32.16, 2.78 s |
| four requests, code | 34.38, 2.84 s | 34.23, 2.80 s |
| after 366 to 2,955 tokens | 21.86, 5.89 s | 21.14, 5.43 s |
| 1,046,941 tokens | 13.7, 288.0 s | 14.2, 280.3 s |

## With a connected screen

Not measured. With the same earlier code (`84301477269`) the start's lowest level was 4.14 GiB on `dgx1`, which has a screen, and 4.54 on `dgx4`. With 0.4 GiB less, the order above would
reach about 2.3 GiB, and 1.8 to 2.1 if somebody counts a million tokens before it. The guard stops the engine at 2.0. Two things would give room without fewer slots: returning the server's
memory after a very long text (about 0.2 GiB), and emptying PyTorch's cache when little is available (0.5 to 1 GiB).

## Cluster shapes

- **Acts on:** the numbers are for one Spark. The scores in pieces act on all shapes.
- **Measured on:** one Spark, 64 KiB pages, without a screen.

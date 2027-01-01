# Remember 1,024 saved ends instead of 256

- **Date:** 2026-12-31
- **Status:** measured on four Sparks (`tp4-ring`), two starts of each arm for 128 people one at a time and one person, one start of each for the rest
- **Base commit:** `180101ae` (candidate-92)
- **One variable:** how many ends the table keeps, `MAX_ENDS` in `runner/prompt_rows.py`

## Why

`2026-12-24-saved-prompt-end` lets a next turn go on from the exact end of the last answer. The table keeps 256 ends. A finished request adds up to two, its prompt's and its answer's, so the
table covers about the last 128 requests. With 128 people, or 64 whose tools send a request of their own now and then, an end is gone before its person comes back. The turn then goes on from its last whole block and
computes up to 256 tokens again. `2026-12-28-shared-kv-blocks` saw the same limit in its simulation: "What is still computed again has left the table of ends".

## The change

1. `MAX_ENDS` is 1,024: about the last 512 requests.
2. `SavedEnds.find` first compares the last token below an end's `low`, then all tokens below it, and passes over the end if they differ. A hit has to share all of them (`start >= saved.low`), so the hits are the
   same. This belongs to the variable: the old search takes four times as long with four times the ends, and the scheduler asks it for waiting requests too.

## What counts as a gain

The first token of next turns falls in both starts with 128 people and one other request each, and nothing else gets worse beyond the spread. If more turns find their end and the first token does not fall, the change is
not worth its memory.

## Which next turns find their end (simulated)

`table.py turns`: the real `SavedEnds` over stand-ins for the block pool and the groups, with the ring's pool of 77,758 blocks. Requests run one after the other, without a drive. Eight rounds; in each, every person's turn and the
others' requests come in a new random order. Lowest and highest of three seeds, in % of the next turns.

| People | Others for each turn | Pool, blocks | 256 ends | 1,024 ends | No limit |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 77,758 | 100 | 100 | 100 |
| 1 | 100 | 77,758 | 42.9 to 71.4 | 100 | 100 |
| 1 | 200 | 77,758 | 28.6 | 100 | 100 |
| 1 | 600 | 77,758 | 0 to 14.3 | 14.3 to 28.6 | 100 |
| 16 | 0, 1 or 2 | 77,758 | 100 | 100 | 100 |
| 64 | 0 | 77,758 | 92.6 to 94.4 | 100 | 100 |
| 64 | 1 | 77,758 | 42.6 to 45.5 | 100 | 100 |
| 64 | 2 | 77,758 | 20.1 to 23.9 | 100 | 100 |
| 128 | 0 | 77,758 | 39.5 to 41.1 | 100 | 100 |
| 128 | 1 | 77,758 | 11.9 to 13.6 | 97.4 to 98.1 | 100 |
| 128 | 2 | 77,758 | 4.8 to 5.7 | 71.4 to 72.2 | 100 |
| 256 | 0 | 77,758 | 10.7 to 12.4 | 91.9 to 92.3 | 100 |
| 256 | 1 | 77,758 | 2.7 to 3.3 | 42.8 to 44.1 | 100 |
| 128 | 1 | 20,000 | 11.9 to 13.6 | 66.1 to 69.5 | 66.1 to 69.5 |
| 16 | 1 | 5,040 | 100 | 100 | 100 |

- **One person alone gains nothing,** nor do 16. One person whose tools send 100 or 200 other requests between two turns does. Those rows rest on seven next turns a seed.
- **Eviction.** Nothing is pinned, as before: a block that is needed is handed out and its end forgotten. With the ring's pool and 1,024 ends that never happened here (first seed), so the table is the limit and not the pool. With 20,000
  blocks the pool is the limit: 597 ends stay, and a larger table would not help. With one Spark's 5,040 blocks and 16 people 167 stay, and the size of the table makes no difference.
- These people come back in a random order. Real ones pause for longer or shorter, which this does not model. An end that is on the drive is not modelled either.

## What a lost end costs (calculated from earlier records)

At most about 0.11 to 0.13 s of the first token on an idle ring, when some 250 rows have to be computed again. Most lost ends lie nearer to their last whole block, so the mean is lower; how the time grows between 3 and 256 rows is
not known here. `2026-12-24-image-prompt-end` has 0.2482 and 0.2471 s before and 0.1202 and 0.1160 s after for a next turn with 271 and 19 rows to compute (tp4-switched);
`2026-12-24-saved-prompt-end` has 0.196 to 0.198 s for 256 rows and 0.072 to 0.086 s for two or three. With 128 people at once, waiting for a seat may hide it. Decode speed should not change.

## Memory

- **Every rank, calculated:** a slot of `PromptRows` holds the last row, 5,120 BF16 values, and a pair of the ring of three layers, 1,024 FP32 values each: 22 KiB. 1,024 slots are 22 MiB instead of 5.5, so **16.5 MiB more**.
  They are taken in one piece with the first row that is kept, after the start. `tp4.json` has `"sink": null`, so there are no sink columns.
- **The scheduler, measured without an engine:** about 10 MiB more on the head, 21.1 instead of 10.7 MiB for the whole stand-in engine with a full table of ends of 250 and 254 tokens
  (Python 3.10, x86). With the slots that is about 27 MiB on the head
- **KV pool and drive:** no block more. A finished request's ends are written to the drive whatever the table's size, so writes stay the same; reads can become more, since more ends are known.

## Time of one search (measured on an x86 server, Python 3.10, not on a Spark)

`table.py search`: a full table of short chats that all begin with the same 200 tokens, which is the worst case for the old comparison. Median of 200 searches (highest), ms. "Before" is the base's `find`. What runs today
is "before" with 256 ends, what this change brings is "after" with 1,024. Run 3, first / second start:

| Table | Search for | 256, before (today) | 256, after | 1,024, before | 1,024, after (this change) |
|---|---|---:|---:|---:|---:|
| ends differ | a new short chat | 4.455 / 4.801 | 0.325 / 0.356 | 17.516 / 18.456 | 0.477 / 0.482 |
| | its next turn | 4.404 / 4.608 | 0.228 / 0.250 | 17.919 / 18.272 | 0.439 / 0.490 |
| | a new prompt of 32K | 4.280 / 4.624 | 0.196 / 0.191 | 17.491 / 18.035 | 0.452 / 0.486 |
| | **a short text of another kind** | 0.652 / 0.701 | 0.302 / 0.327 | 2.289 / 2.412 | **1.091 / 1.075** |
| ends alike | a new short chat | 4.547 / 4.674 | 0.634 / 0.652 | 19.331 / 18.864 | 2.747 / 2.784 |
| | its next turn | 4.272 / 4.527 | 0.491 / 0.546 | 18.492 / 17.591 | 2.144 / 2.123 |
| | a new prompt of 32K | 4.259 / 4.518 | 0.148 / 0.149 | 18.474 / 17.556 | 0.459 / 0.453 |
| | **a short text of another kind** | 0.701 / 0.778 | 0.429 / 0.433 | 3.050 / 2.810 | **1.694 / 1.598** |

"Alike": the chats also have one length and one last sentence, and differ in one token before it.

- **Slower than today:** a short text that shares nothing with the table, by 0.4 to 1.0 ms. The old comparison ended at its first token, and there are four times as many ends to pass over. Only ends of texts under one whole
  block are compared with it, and this table has no others. If 128 such prompts wait and one step searches for all of them, that is 0.05 to 0.13 s more in that step on this CPU (calculated). For texts with the common opening the same
  step gets shorter.
- `find` in run 1 gave the same picture: 4.4 to 4.9 ms today, 0.49 ms after for ends that differ, and 0.745 against 1.117 ms for the text of another kind.

**`table.py same`:** the old and the new `find` gave the same hit in 18,000 searches over random texts, some with images; 7,379 of them found an end.

**A finished request** costs the table 0.34 ms instead of 0.19 (`save` for the prompt and the answer, median, both starts), with the same short chats. With a drive it also walks over all ends once: 0.10 ms instead of 0.03.

## Every run so far

| Run | What | Result |
|---|---|---|
| 1 | `same`, `search`, the client against a small fake server | `same` passed. `search` stopped at an assertion of `table.py` before "ends alike" with 1,024 ends: two chats could draw the same token, so the table was not full. The client worked, but sent the people in one fixed order, with which 64 people and 1 other just fit into 256 ends. Since then every round has a random order, as in `turns` |
| 2 | `turns` | the table above |
| 3 | `same`, `search` twice with a different token for every chat, and the client with its new order | All finished; the tables above. Exact ends the client counted on the fake server, 256 / 1,024 ends: 128 people and 1 other 11 to 13% / 82%, 64 and 1 other 38 to 39% / 100%, 128 and no others 34% / 94%, 1 person 100% / 100%. The fake server renews every older end of a chat too, which the real table does not, so it finds fewer than `turns`. This checks the client only |

## Commands

```bash
git show 180101ae:packages/spark_ds41/spark_ds41/model/saved_ends.py > /tmp/old.py
cd experiments/2026-12-31-more-saved-ends
python3 table.py turns                       # five minutes
python3 table.py same --old /tmp/old.py
python3 table.py search --old /tmp/old.py
```

On a ring, each arm started twice with an empty KV cache, `HEAD` the first node:

```bash
python3 chats.py http://HEAD:8000 --people 128 --others 1 --turns 5 --at-once 1 --seed 1 --out 128-1-alone.json
python3 chats.py http://HEAD:8000 --people 128 --others 1 --turns 5 --seed 2 --out 128-1.json
python3 chats.py http://HEAD:8000 --people 64 --others 1 --turns 5 --at-once 1 --seed 3 --out 64-1-alone.json
python3 chats.py http://HEAD:8000 --people 64 --others 1 --turns 5 --seed 4 --out 64-1.json
python3 chats.py http://HEAD:8000 --people 128 --others 0 --turns 5 --seed 5 --out 128-0.json
python3 chats.py http://HEAD:8000 --people 1 --others 0 --turns 20 --seed 6 --out 1-0.json
python3 chats.py http://HEAD:8000 --people 1 --others 200 --turns 8 --seed 7 --out 1-200.json
```

## On four Sparks

Revision 7's image with `saved_ends.py` and `prompt_rows.py` mounted over it, the KV cache empty. Order of the starts: base, change, change, base. `chats.py` with `--turns 3 --answer 32` one at a time, `--turns 4 --answer 64` all at once, `--turns 8` for one person; seeds as in the results. `exact end` is the share of next turns that compute at most 8 tokens of the old text again. `-`: not run in the first pair.

| | 256, start 1 | 256, start 2 | 1,024, start 1 | 1,024, start 2 |
|---|---:|---:|---:|---:|
| 128 people, 1 other, one request at a time: exact end | 18.4% | 18.0% | 97.3% | 97.3% |
| 128 people, 1 other, one request at a time: first token, mean, s | 0.144 | 0.142 | 0.076 | 0.076 |
| 128 people, 1 other, one request at a time: first token, 90%, s | 0.188 | 0.185 | 0.084 | 0.084 |
| 128 people, 1 other, one request at a time: output, tok/s | 58.9 | 59.8 | 65.9 | 65.9 |
| 128 people, 1 other, all at once: exact end | - | 41.4% | - | 99.5% |
| 128 people, 1 other, all at once: first token, mean, s | - | 6.333 | - | 5.599 |
| 128 people, 1 other, all at once: first token, 90%, s | - | 9.515 | - | 8.587 |
| 128 people, 1 other, all at once: output, tok/s | - | 373.1 | - | 417.9 |
| 64 people, 1 other, one request at a time: exact end | - | 54.7% | - | 99.2% |
| 64 people, 1 other, one request at a time: first token, mean, s | - | 0.112 | - | 0.075 |
| 64 people, 1 other, one request at a time: first token, 90%, s | - | 0.179 | - | 0.084 |
| 64 people, 1 other, one request at a time: output, tok/s | - | 62.5 | - | 65.6 |
| 16 people, no others, all at once: exact end | - | 100.0% | - | 100.0% |
| 16 people, no others, all at once: first token, mean, s | - | 0.258 | - | 0.262 |
| 16 people, no others, all at once: first token, 90%, s | - | 0.271 | - | 0.270 |
| 16 people, no others, all at once: output, tok/s | - | 294.4 | - | 293.8 |
| 1 person: exact end | 100.0% | 100.0% | 100.0% | 100.0% |
| 1 person: first token, mean, s | 0.074 | 0.077 | 0.074 | 0.076 |
| 1 person: first token, 90%, s | 0.086 | 0.090 | 0.087 | 0.087 |
| 1 person: output, tok/s | 83.2 | 82.0 | 83.5 | 82.4 |

Both parts of the criterion hold for 128 people: more turns find their end, and the first token falls in both starts. One person gains nothing, as expected.

Writing alone (chat, code, edits, 1 and 16 streams) is level; `results/writing.txt`.

In the image with vLLM: the changed test files and the two beside them, 118 passed; the base fails one of the new tests, as it should. The repository's own suite (`tests/`, 1,400 tests) gives the same result with and without the change.

Temperature 0: `experiments/2026-10-12-r6g/token_determinism_text.py --tokens 192 --wide` with long prompts of 6,358 and 14,816 tokens: no token and no logprob differs in any case, a repeated prompt from the cache included, and all digests are those of the base.

## What was not tested

- The commands above with 200 other requests for one person, and 128 people without others.
- The `release` suite, 64 KiB pages and the memory saver.
- The lowest free memory of each node; the 16.5 MiB a rank are calculated.
- The time of a search on a Spark's CPU by itself.
- The drive: how many more reads there are.

## Cluster shapes

- **Acts on:** every shape; the table is the same everywhere. The simulation is for `tp4-ring`'s pool.
- **One Spark:** 16.5 MiB more there too, from the little that is free. Its small pool gives ends up before the table is full, unless the drive has them. Not simulated with the drive.
- **To test on four Sparks:** the commands above.

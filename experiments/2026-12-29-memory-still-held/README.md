# What still holds memory on one Spark, and how many token rows an engine needs

Status: counted from records and from one boot that lists the engine's memory. Nothing here is built.

Shape: one Spark (`tp1`), candidate-91 r12 with the freed memory (`dc0597a3b74`), 5,816 expert slots of 17.3 MiB, 563 of
them for prompts. Three and four Sparks keep all experts in memory and gain no slots from this.

## Token rows

The token table (129,280 rows of 7,680 bytes, 948 MiB) is read for a few rows a step. Reading it from the checkpoint file
was taken out, because a kernel may not read file memory
(`2026-12-28-one-spark-gains`, "Host memory that kernels read"). The question here: how many rows
would have to stay in memory, if the others came from the drive as copies?

`collect.py` takes the recorded answers out of this repository, `token_rows.py` counts. 1,475 answers, 211,957 tokens,
13,294 different ones.

| rows in memory | MiB | fixed set, the most frequent of other text | rows that follow use |
|---|---|---|---|
| 4K | 30 | 28.3% missing | 11.6% missing |
| 8K | 60 | 19.9% | 6.5% |
| 16K | 120 | 11.2% (one token in 9) | 3.4% (one in 29) |
| 32K | 240 | 4.3% (one in 23) | 1.55% (one in 64) |

- "Other text" is 28.3 million tokens of documentation and source code, not the answers. "Follow use" starts from the
  same rows and drops the row unused for longest; the mean of five orders of the answers.
- The answers' own 11,175 most frequent tokens cover 99%, 13,083 cover 99.9% and 13,273 cover 99.99%: no set chosen
  beforehand reaches that. Low token IDs are no better choice: IDs below 16K, 32K and 64K are 82.8%, 90.4% and 96.1%.
- Only final answers were counted. Drafted tokens that were rejected are not recorded, and they need rows too.

So a set of 16K to 32K rows needs a right way for a missing row. Two facts for it:

- A prompt's tokens are known when the request arrives; its rows can be read ahead.
- On one Spark the CPU does not know drafted tokens before the step starts. The GPU writes their IDs to pinned memory, a
  reader polls for them, and the gather waits on a control word (the Engram rows work like this). The same way could
  serve token rows: a map from ID to row (0.5 MiB), and a wait only if a row is missing. One read from the drive
  would take about 100 to 300 us. **This is an estimate, not measured**, against a step of about 114 ms.
- Two places read the table: the model's embedding, and the drafter for the token it starts from.

**Worth: about 42 slots, not 55.** The table's 948 MiB are 55 slots, but the table lies in the display's reserve (1,968 MiB at
most). Without it the reserve takes the two halves of the output head (631 MiB) and two tables of the drafter's head (79 MiB)
instead, and only those free ordinary memory. A boot without the table shows it: 1,720 MiB in the reserve instead of
1,957, and 7.71 GiB of weights in ordinary memory instead of 8.43 (`2c5b6873489` against `dc0597a3b74`; other parts differ
too). The 240 MiB left in the reserve hold 16K rows with room to spare; 32K rows need all of it (1,720 + 240 of 1,968).

## What holds memory

`results/tensors.txt` lists the GPU tensors by holder after prompts of about 30,000 and 120,000 tokens (`node.sh` of
`2026-12-28-one-spark-gains` with `TENSORS=1`, groups `warm,longer`; the list is made by
`2026-12-28-memory-for-experts/tensor_list.py`). It gives each tensor's size. "Kept" is what has memory between long
prompts: of a buffer with a row for each of a prompt step's 32,826 tokens, the first 4,096 rows (`prompt_memory.py`).

| holder | size, MiB | kept, MiB | for |
|---|---|---|---|
| expert slots | 65,430 + 32,715 | all but the 563 slots for prompts during one | experts' weights |
| their scales | 511 + 256 | the same | |
| linear layers | 7,420 | all | attention and other weights |
| KV cache | 2,624 | all | conversations |
| output head | 948 | all, in the reserve | |
| token table | 948 | all, in the reserve | see above |
| output head in two halves | 631 | all | fast choice of the next token; beside the full head |
| workspaces, two | 671 together (641 + 30) | what small steps asked for, up to 288 | kernels' scratch memory |
| position tables | 512 | rows in use | |
| Engram's staged rows | 385 | 48 | rows of a step on the GPU |
| Engram's rows in host memory | 385 (two) | 48 | where the drive writes them |
| `EncoderRunner.inputs_embeds` | 321 | 40 | embeddings of a step with pictures |
| `DSparkSpeculator.hidden_states` | 321 | 40 | the drafter's input from the model |
| `DeepseekV4Model._encoder_only_zeros` | 321 | 40 | zeros given back by a step that runs only the encoder half |
| attention's `_candidates` | 257 | 32 | candidate blocks of the sparse attention |
| next layer's router weights | 146 | all | experts are read ahead with them |
| exceptions of the packed experts | 84 + 42 + 24 + 8 | all | |
| compressor buffers, five; attention's `topk_indices` | 289 + 64 | 44 | |
| drafter's token table | 64 | all, in the reserve | |
| buffers without a name | 14 to 70 each | all | |
| graphs | about 980 | all | not in the list; from the engine's log |

**The four buffers of 1,220 MiB** (`inputs_embeds`, `hidden_states`, `_encoder_only_zeros`, `_candidates`) are already
lent: 152 MiB of them are kept between long prompts. What remains to gain there: up to those 152 MiB (9 slots) all the
time, and up to 1,220 MiB during a prompt step of more than 4,096 tokens. `_encoder_only_zeros` holds nothing but zeros,
and `inputs_embeds` is for steps with pictures. Whether two of the four can share memory in one step was not checked.

An earlier summary of these figures gave the token rows 48 and 41 slots, two workspaces of 641 MiB each, and the four
buffers without what they lend. The figures above replace it.

Host memory in the same boot, at its end: engine process 3.24 GiB (1.1 GiB anonymous, 0.93 heap, 0.44 shared, 192 MiB
of it for reading experts; 0.6 libraries and other files), API server 1.25, `dockerd` 0.20, page cache 3.73.
4.34 GiB were available.

## Again

```bash
E=experiments/2026-12-29-memory-still-held
python3 $E/collect.py 4cb84248b09 recorded.json   # 1,288 texts and 187 lists of token IDs; the input of the count
python3 $E/token_rows.py recorded.json TOKENIZER.json docs packages /usr/lib/python3.14 /usr/local/lib/python3.14/dist-packages/torch
```

The count ran on a node in the image `spark-ds41f:exp-candidate-91-r12` with the checkpoint's `tokenizer.json`, without
network, beside nothing that was timed; its output is `results/token-rows.txt`. `collect.py` was checked: it gives
the input of that count byte for byte.

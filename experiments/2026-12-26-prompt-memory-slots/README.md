# Slots in the memory that long prompts leave

Base commit: `2400d0aefc6` (`exp/2026-12-26-drafter-waits`), profile
`experiments/2026-12-26-expert-read-options/tp1.json`.

A 16K prompt chunk needs about 2.5 GiB for its hidden states and other buffers. PyTorch keeps that
memory reserved afterwards, so on one Spark it holds nothing while the engine decodes. Measured on
sp5 (`exp/2026-12-26-prompt-memory`, a log line per prompt step):

| | reserved by PyTorch | available |
| --- | ---: | ---: |
| before the first long prompt | 14.81 GiB | 7.12 GiB |
| after a prompt of 116,869 tokens | 18.23 GiB | 3.68 GiB |

`expert_offload.prefill_memory_slots` gives the last slots of the pool memory of their own mapping.
Before a step of 1,024 tokens or more, the experts there that are worth keeping move to other slots
and the memory is freed. Four small steps after the prompt, PyTorch's cache is emptied and the slots
get memory again, if 3 GiB stay available. Releasing 3 GiB takes 38 ms and mapping it 118 ms (sp5).

One variable: `global_slots` 5,320 to 5,520, of which 200 are such slots.

## Runs

`experiments/2026-12-26-expert-read-options/client.py`, the groups `warm`, `prose-c1`, `code-c1`,
`prose-c4`, `code-c4` (two or more passes of 256 output tokens per prompt, temperature 0) and
`prefill-131072`. Base: `final-f1` and `final-f2` of the read options, 5,320 slots. Slots: commit
`1d4f9e822cd`, `tp1.json`, boots `slots-s1` (sp5) and `slots-s2` (sp8).

| | base f1, f2 | slots s1, s2 | |
| --- | ---: | ---: | ---: |
| prose, 1 stream, tok/s | 16.84, 16.77 | 17.08, 17.10 | +1.7% |
| code, 1 stream | 21.61, 21.51 | 22.19, 22.06 | +2.6% |
| prose, 4 streams | 25.78, 25.59 | 26.55, 26.45 | +3.2% |
| code, 4 streams | 24.88, 24.54 | 26.27, 26.38 | +6.5% |
| read per token, prose 1 | 536, 536 MB | 514, 515 MB | -4.0% |
| read per token, code 1 | 521, 522 MB | 496, 499 MB | -4.6% |
| read per token, prose 4 | 465, 469 MB | 441, 444 MB | -5.2% |
| read per token, code 4 | 530, 538 MB | 503, 498 MB | -6.3% |

All 32 answers are the base's on both boots. The least memory available was 3.64 GiB (s1) and
3.84 GiB (s2), 4.1 GiB at ready.

Long prompts, seconds to the first token:

| | base f1, f2 | slots, after decoding (s1, s2) | slots, in the base's order (h1) |
| --- | ---: | ---: | ---: |
| 116,869 tokens | 49.59, 49.74 (408 GB) | 51.94, 52.16 (435, 436 GB) | 50.03 (412 GB) |
| 112,384 tokens, next | 46.03, 46.16 (368 GB) | 45.88, 45.89 (370 GB) | 45.54 (364 GB) |

The base ran a prompt of 26,144 tokens first, s1 and s2 did not. `host-h1` did
(`exp/2026-12-26-prompt-gpu-timeline`, `54eb3fd02af`: the same slots, with measurement marks), and
there the 27 GB more are gone. Its 26,144-token prompt took 19.55 s (191 GB) against 18.6 s
(181 GB) in the base, where decoding at 8 streams came before it instead of one stream. That one
comparison is open: a prompt right after decoding may pay up to 1 s for the slots it takes back.

## Where a step's time goes (`host-h1`)

Decode, one stream, the host's part of a step, ms (`runs/host-parts-h1.txt`, 2,048 steps):

| before the reads start | | after | |
| --- | ---: | --- | ---: |
| earlier waits | 2.5 | launch of the hits and guesses | 9.2 |
| usage snapshot | 1.2 | launch of the misses, with their wait for w2 | 22.6 |
| split, pair weights, which are missing | 1.7 | | |
| victims and submission | 9.6 | | |

The drive starts on the first request of a submission while the rest are queued, so only the 5 to
6 ms before it are lost for certain, of about 117 ms.

A steady 16,392-token prompt chunk takes 5.4 s (`runs/prompt-gpu-h1.txt`, GPU time between marks).
The GPU waits 0.8 to 1.0 s of that for reads, in the layers with missing experts. In the 8 layers
without any there is no mark for waiting: they take 278 ms, the others 209 ms without their waits,
so up to 0.5 s more may be waiting. The rest, 4.0 to 4.6 s, is GPU work. The first chunk waits 3.8 s
(second prompt) to 6.0 s (first), and the last chunk loads layers 20 to 39 cold, 56 GB.

## Conclusion

Keep for decode: +1.7 to +6.5% with the same answers. Not promoted.

## 32K prompt chunks in that memory (`tp1-32k.json`)

A 32,776-token chunk reads each layer's missing experts once for twice the tokens, and needs 3.6 GiB
more while the prompt runs. 400 slots lend it: 5,400 in all. Boot `chunks32-k1` (sp7, `9f23e34404c`):

| | base f1, f2 | 16K, 5,520 slots | 32K, 5,400 slots |
| --- | ---: | ---: | ---: |
| 26,144 tokens, first token | 18.6 s, 181 GB | 19.6 s, 191 GB | 15.5 s, 146 GB |
| 116,869 tokens | 49.7 s, 408 GB | 50.0 s, 412 GB | 42.7 s, 306 GB |
| 112,384 tokens, next | 46.1 s, 368 GB | 45.5 s, 364 GB | 41.6 s, 295 GB |
| prose, 1 stream, tok/s | 16.81 | 17.09 | 17.01 |
| code, 1 stream | 21.56 | 22.13 | 21.91 |

The least memory available was 3.71 GiB. The answers are the same.

**The 400 slots did not come back.** After the prompts 9.56 GiB were available and the slots need
6.65, which would have left 2.91 GiB, under the 3 GiB that must stay. The engine kept decoding with
5,000 slots. The pass after the prompts (`chunks32-k1-again`): 16.98 and 21.48 tok/s with one stream,
prose and code, and 23.55 and 22.89 with four. A boot that got them back is 5 to 6% faster there with
one stream and 15% with four, of which the row price is 2 to 3% (`combined-c2`). The answers are the
same. So this shape has to hold fewer slots: `experiments/2026-12-26-draft-row-price/tp1-32k.json` holds 5,370.

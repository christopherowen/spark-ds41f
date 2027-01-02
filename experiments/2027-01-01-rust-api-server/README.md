# vLLM's Rust API server instead of the Python one

Base: candidate 92, revision 9 (`87c073f40e1`), vLLM `770a0d5eab90` (v0.36.0). Status: in candidate 92 for every shape since revision 11, as its only server. Result: [With the final image](#with-the-final-image).

## Question

vLLM has a second API server in Rust (`vllm-rs`, off by default, "experimental" in its README). Is it smaller and faster than the
Python server, for one to four Sparks? If it is, it becomes the only server for every shape, with no switch left behind.

## The one variable

The program that takes the requests. Engine, model, kernels and expert slots stay as they are, except where the memory that is
freed is turned into slots, which is measured on its own.

## Steps

1. Memory without an engine: `measure.sh`, both servers.
2. Prompts without an engine: `prompts.py` sends the same chats to both and compares the token ids.
3. Our server patches: what Rust has, what is ported, what is not needed.
4. Answers and speed with the engine, one to four Sparks.
5. Slots: the most that keep 2.6 GiB available on every node (`../2026-12-29-two-spark-memory-to-slots/after.py`).

`node.sh` runs 1 and 2 on a Spark. `options.json` is the command line of a served engine on four Sparks, with a local address.
The profiles `-python` and `-rust` build on the candidate's profiles of revision 9: to repeat those runs, check out the commit in their record (`summary.txt`, last `a2387fafc28`). `-r11` is the candidate after the switch.
`serve.sh PROFILE OUT` is one start of the engine with `tp1` to `tp4`, `-python` or `-rust`: `answers.py` (every form of request,
greedy or seeded), `speed.py` (first token and decode, requests that start together) and the memory of every node. The Rust profiles
mount the server, `spark_ds41/supervise.py` and three changed Python files (`overlay/`) into the image of revision 9; `vllm/` has the same as patches.

## Our server patches

| Patch of candidate 92 | What for | With the Rust server |
|---|---|---|
| 0009, 0028, 0037, 0038 | the names `-weightless`, `-lite`, `-ultra`: marks, sampling defaults, effort, answer by that name, no forged marks | ported (0063) |
| 0009, 0037, 0038 | cached blocks of the names kept apart | was broken: the Rust server hashes prompts itself and knows no marks. Fixed in the engine (0068) |
| 0009 | keep-alives in streams | it has them, off by default; now every 15 s (0068) |
| 0014 | requests that arrive together at an idle engine | ported, without a change of the protocol (0065). That was not enough: with the engine, with eight prompts of 1,184 tokens, one missed the first step in 8 of 12 groups and came 1.1 s later, with the Python server never. 0073 holds a burst open until nothing has arrived for 1 ms; with the engine all eight then start together (spread 1.4 ms) on two Sparks. On one Spark one of eight still got the first step alone in 4 of 18 groups: each request now says how many there are, and the engine waits for all, at most 10 ms (0077, `scheduler/burst.py`, and 0080, without which the number got lost). The cause was the 1 ms: requests of one client come up to 3.1 ms apart. 0081 waits as long as a split would cost, up to 10 ms on one Spark. No group of 18 was late after it in a fresh engine, on one Spark and on two. After other work one Spark still split some, for a reason outside the server ([record](../2027-01-02-shared-opening/README.md)) |
| 0016 | usage in Anthropic's `message_start` | it has it |
| 0021 | `thinking_token_budget`, `repetition_detection` in every API | it has them; the Anthropic stop reason ported (0063) |
| 0022, 0055 | incomplete and cut-off tool calls | it has both |
| 0027 | special tokens spelled out in a client's text stay text | it has it |
| 0027 | tool namespaces | ported (0063) |
| 0029 | a limit on tool calls that are held back in silence | ported (0063) |
| 0039 | `thinking_mode` | ported (0063) |
| 0055 | `reasoning_content`; efforts `minimal`, `medium`, `ultra`; `thinking: {"type": ...}` | ported (0063) |
| 0040, 0057 | JSON objects and lists in tool arguments stream while they are written, if a grammar keeps them valid | ported for tools with `strict: true` (0070) and, with 0079, for every call that a grammar covers: forced calls, `parallel_tool_calls: false`, an answer format next to tools |
| `lite`'s thinking limit | 512 tokens | nothing to do: the engine keeps it |
| 0044 | images are resized while they are decoded | replaced: decoded whole and resized with the model's own arithmetic, at most 256 MiB at a time (0066) |
| 0049, 0050 | routes we do not serve, because they need no key | `/invocations` and `/ping` are not there, `/scale_elastic_ep` only answers 501; `/generative_scoring` ran the model without the key and now needs it (0071) |
| 0034, 0054, 0061, 0062 | memory and speed of the Python server | not needed |
| `VLLM_MAX_IMAGE_PIXELS` | downscales images over 16.8 million pixels at decoding | the Rust server refuses to start with it; left out |
| counters | `vllm:spec_decode_num_draft_tokens_per_pos`, which Sonar reads | ported (0064) |
| attention-sink detector (on in the releases, off in candidate 92) | `vllm:sink_*`, its part of the log line, `usage.sink_rejection`, logprobs of a token it replaced | the Rust server skipped all four fields without a word, and with them every logprob of a request while the detector is on. Ported (0071) |
| CPU lists | the API server on its own cores | the Rust server had every core of the container; fixed (0068) |
| memory | Python: 0062 gives it back after a long request | the Rust server's allocator kept freed memory; now it gives it back at once (0068) |
| 0009 and the prompt | a response format's schema in the prompt, strict schemas refused as DeepSeek refuses them, `tool_choice: none` without tools, `</think>` for past turns without reasoning, no second blank line before calls, tools in front of the conversation | ported (0067) |
| the end of the prompt | a chat that ends with the assistant's answer gets a new turn; `"prefix": true` on that answer lets the model continue it (DeepSeek's prefix completion), and goes on with the reasoning if there is nothing else yet | the Rust server let the model write after the closed answer, ignored `prefix` and closed the reasoning. Ported (0072) |
| system messages later in a chat | stay where they are, also on `/v1/messages`, where Claude Code sends its reminders | the Rust server made developer messages of them on `/v1/messages`, which DeepSeek's format drops from earlier turns: the model never saw them. Fixed (0074), with `tool_removal` and the image tokens in `usage` |
| custom tools and images in tool results on `/v1/responses` | a custom tool is a function with one text argument; a result may hold an image | the Rust server refused the whole request. Images: upstream's fix after v0.36.0 (#69671, patch 0075); custom tools: ported (0076), with their streamed events |
| numbers, tools without parameters | `1e-05`; no `"parameters": null` | the Rust server wrote `0.00001` and the `null`; now as DeepSeek's encoder (0067). The Python server still writes `null` for a missing description or parameters |

## What is lost

Routes, counters, options and refused fields of both servers were compared on 1 January, and every field the engine sends.

Closed with 0071: the sink counters and logprobs above, and requests on `/v1/messages` that the Rust server refused with 400 and the Python server takes: a temperature above 1, context edits other than "clear thinking, keep all"
(the Python server takes and ignores them, and now this one too), tool names with other characters than letters, digits, `_` and `-` or over 128 long. `output_format` is honoured; the Python server ignored it.

Closed with 0078 and 0079, tested without an engine so far (`restored.py` checks both with one):

- Logprobs on `/v1/responses` (`top_logprobs`, `include: message.output_text.logprobs`): upstream's code of 18 December (#74873 to #74875). `bytes` is the UTF-8 of each token as it decodes on its own, as in the Python server. Upstream later changed that to the raw bytes of tokens that hold part of a character (#74579); that needs a token decoder that v0.36.0 does not have, so it comes with the next vLLM.
- Lists and objects in the arguments of a forced call stream while they are written.

Left, with the Rust server:

- `/v1/responses` has no `enable_response_messages`.
- No `mm_processor_kwargs` and `media_io_kwargs` per request, no `prompt_embeds`, no `/docs` page.
- Images of 192 million pixels are refused; those over 16.8 million are no longer shrunk before the model's own resizing.
- The counter `vllm:tool_call_parser_invocations_total` (see "Counters").
- An image whose blocks are cached is decoded and prepared again in every turn; the Python server sends the engine only its name. With the engine that costs nothing one can see: the second request with the same image took 1.70 s with Rust and 1.78 s with Python on four Sparks.

Not lost: the cache of processed images (0 in our configuration), stored and background responses (they need a setting we do not set), Anthropic's server tools (refused by both), limits the engine keeps itself.

## What the first steps showed

**Prompts.** The Rust server gives the text of our Python encoder for 362 of 362 chats (`prompts.py`'s list, encoder and server on one x86 machine, 1 January). Before 0067, 108 of 285 comparisons on a Spark differed
(`receipts/node/prompts-before-the-prompt-rules.txt`); most of those only because the Python side of that run refused tools. That comparison used the encoder alone.
On a Spark, both servers of the image with 0067 to 0071 and token ids (`receipts/node/prompts.txt`): 377 the same, 21 different. 20 were chats that end with the assistant's answer, a rule that sits
behind the encoder in our Python server; 0072 has it. The comparison also had a hole: it asked both servers for the token count of `/v1/messages`, which neither has without an engine, and counted two refusals as the same. The engine run showed what it hid (0074). Now it compares the prompts of 24 such requests and the image data, and a missing path counts as a difference.
The other one is meant: for a tool with nothing but a name DeepSeek's encoder writes the name only, the Python server `null` for the rest. What the list calls `parameter` are defaults that the Rust server fills in later.

With 0072 to 0076 (`170ec2c9f793bcc6`, 1 January) the list has 563 requests, `/v1/messages`, `/v1/responses` and image data included: 553 the same, no difference in the image data, 10 different:

- Four are tools without a description, where the Python server writes `null` and DeepSeek nothing. Three of them are custom tools.
- Two are `/v1/messages` that end with an answer to be continued. The Rust server lets the model continue it, as Anthropic documents it; the Python server closes the answer and starts a new turn.
- A later system message with two blocks: the Rust server puts a blank line between them, the Python server nothing.
- Claude Code's billing header in one block with other text: the Python server drops the text too.
- `/v1/responses` with a schema: only the Rust server writes it into the prompt, as both do for chats.
- `/v1/messages` with a schema was not compared: the detour that gives the Python server's prompt without an engine fails for it.

What the Python server leaves to the GPU, the normalisation of the pixels, was done for it as DeepSeek does it: the Rust server sends those numbers for every one of the 256 values. The GPU's sum may end one bf16 step beside
them at 127, the grey of the padding. That is the one thing left that can explain why both servers word answers to images differently while each repeats its own.

**Memory without an engine** (dgx1, image of revision 7, anonymous memory in MiB, `receipts/node/`):

| | Python | Rust |
|---|---:|---:|
| after the start | 934 | 62 |
| after a text of 982,474 tokens | 979 | 155 |
| after eight texts of 900,000 characters at once, three times | 1,330 | 160 |
| highest, with file pages | 2,411 | 194 |
| time for 982,474 tokens | 1.31 s | 0.02 s |
| longest wait for `/health` meanwhile | 50 ms | 10 ms |

**The process beside it.** vLLM's Rust server does not replace a Python process, it adds one: the process that started it stays and waits. With the engine's configuration loaded such a launcher held 1,003 MiB (`../2026-10-29-headless-memory`), as much as the Python
server (1,031 MiB with an engine on four Sparks). As vLLM ships it, the change therefore saves nothing on the head. With 0069 that process replaces itself with `spark_ds41/supervise.py` once both are up, which holds less than 20 MiB (`packages/spark_ds41/tests/test_supervise.py`).
By calculation the head then has about 0.85 GiB more, 100 slots of 8.51 MiB. The other nodes have no such process: their worker runs in the launcher. To be measured with the engine.

**Very large images** (x86, MiB in all, before and after 0066 and 0068): four of 48 million pixels at once 1,565 to 1,673, now 570; four of 132 million 3,513, now 840; afterwards about 400.

**Tests of the Rust tree with all patches up to 0076:** chat 637, server 954, parser 749, command line 170, engine link 199 (its test against messages that Python encodes needs `uv`; here a stand-in ran it with Python 3.14), metrics 29 passed.
With 0079: chat 651, server 964, parser 752, text 160, command line 156 and its others, all passed.
The engine runs use the candidate's own setting, where the sink detector is off; 0071's part for it is therefore only tested with such messages, not with an engine.

## With the engine

`serve.sh`: the candidate's own profile and the same with the Rust server, two starts each in the order A B B A, engine, kernels and slots the same. Median time to the first token in ms (mean over the requests that start together) and tokens per second.

**Four Sparks** (`tp4-ring`, 1 January, Rust server `d2f82b3ce6513226` and `170ec2c9f793bcc6`):

| Requests × prompt tokens | Python 1 | Python 2 | Rust 1 | Rust 2 |
|---|---:|---:|---:|---:|
| 1 × 55, first token | 88.2 | 87.3 | 86.6 | 87.2 |
| 1 × 55, tokens per second | 89.06 | 89.20 | 88.85 | 88.99 |
| 8 × 55, first token | 173.3 | 174.3 | 159.4 | 157.7 |
| 8 × 55, tokens per second | 258.94 | 258.49 | 259.48 | 259.71 |
| 1 × 1,164 | 280.9 | 282.3 | 278.8 | 276.7 |
| 8 × 1,184 | 926.2 | 922.5 | 881.8 | 881.3 |
| 8 × 8,538 | 3,737 | (902) | 3,604 | 3,603 |
| 1 × 36,184 | 2,345 | (314) | 2,246 | 2,364 |
| 4 × 35,693 | 5,787 | (647) | 5,653 | 5,636 |
| lowest available memory on the head, GiB | 11.13 | 12.32 | 11.98 | 11.93 |

**Later builds seemed about 1% slower with one short request (46.2 to 46.5 tok/s); they are not.** They ran later in the day, and every version got slower over the day. So revision 9 (Python server), 10 (Python server, more saved ends) and 11 (Rust server) ran back to back in the evening, each with its own package and 10,900 slots, on two pairs in opposite orders (`tp2-asis.json`, `tp2b-asis.json`, commits on `exp/2027-01-01-two-spark-revisions`, 20:18 to 20:33 UTC):

| Tokens per second | dgx1+2 (9, 10, 11) | dgx3+4 (11, 10, 9) |
|---|---|---|
| revision 9, one and eight requests of 55 tokens | 46.04, 138.43 | 46.04, 138.50 |
| revision 10 | 45.90, 138.14 | 45.96, 137.77 |
| revision 11 | 46.05, 138.52 | 45.95, 137.92 |

Revision 11 is 0.1% and 0.2% from revision 9, as far as two runs of one version lie apart. One request by time of day, in UTC, all versions: 46.7 to 47.1 from 11:53 to 12:46, 46.4 to 46.5 from 13:53 to 14:06, 46.2 to 46.4 from 15:04 to 16:06, 45.9 to 46.05 from 20:22 to 20:33; revision 9 alone went from 46.94 to 46.04. With eight requests there is no such trend. What makes one request slower over a day is not known. So compare versions only back to back.

In brackets: the long prompts of Python 2 came from the cache on the drive, which outlives the engine (`saved_slots.py`) when the next start has the same profile. That start therefore also used less memory. Later runs have new long texts in every start.

**Three Sparks** (`tp3-chain`, order Rust, Python, Python, Rust, server `170ec2c9f793bcc6`):

| Requests × prompt tokens | Python 1 | Python 2 | Rust 1 | Rust 2 |
|---|---:|---:|---:|---:|
| 1 × 55, first token | 107.5 | 108.2 | 104.3 | 106.1 |
| 1 × 55, tokens per second | 67.61 | 67.29 | 67.30 | 67.45 |
| 8 × 55, first token | 196.7 | 193.3 | 180.0 | 183.3 |
| 8 × 55, tokens per second | 206.59 | 206.16 | 205.39 | 207.19 |
| 1 × 1,166 | 362.9 | 356.8 | 350.3 | 354.3 |
| 8 × 1,186 | 1,317.7 | 1,283.4 | 1,275.0 | 1,268.9 |
| 8 × 8,541 | 5,363 | 5,320 | 5,213 | 5,293 |
| 1 × 36,187 | 3,716 | 3,699 | 3,656 | 3,677 |
| 4 × 35,696 | 9,549 | 9,482 | 9,437 | 9,446 |
| lowest available memory on the head, GiB | 9.21 | 9.20 | 9.95 | 9.90 |

**Two Sparks** (`tp2-direct`, 10,900 slots). Two pairs of Sparks; on the first pair Rust 1 and 2 ran before 0073, where one request of eight often missed the first step.

| Requests × prompt tokens | Python, pair A | Python, pair B | Rust with 0073, pair A | Rust with 0073, pair B |
|---|---:|---:|---:|---:|
| 1 × 55, first token | 147.1, 146.1 | 147.4, 147.8 | 145.4 | 144.6 |
| 1 × 55, tokens per second | 46.94, 46.78 | 46.74, 46.80 | 46.87 | 46.70 |
| 8 × 55, first token | 372.0, 370.4 | 375.7, 370.8 | 357.0 | 359.4 |
| 8 × 55, tokens per second | 139.10, 138.32 | 137.87, 138.30 | 137.76 | 137.86 |
| 1 × 1,164 | 1,347, 1,349 | 1,354, 1,352 | 1,336 | 1,342 |
| 8 × 1,184 | 3,196, 3,180 | 3,210, 3,194 | 3,131 | 3,137 |
| 8 × 8,538 | 11,082, 11,081 | 11,009, 11,030 | 10,888 | 10,943 |
| 1 × 36,184 | 6,128, 6,098 | 6,141, 6,134 | 6,076 | 6,077 |
| 4 × 35,693 | 15,484, 15,428 | 15,615, 15,408 | 15,421 | 15,427 |
| lowest available memory, head / peer, GiB | 2.28 / 4.49, 2.27 / 4.48 | 2.73 / 4.32, 3.17 / 4.79 | 3.04 / 4.48 | 3.48 / 4.36 |

The head's memory minus the peer's shows the server's part, because what the engine itself takes differs from start to start by 0.47 GiB on both nodes, with either server: the Rust server leaves 0.77 GiB more on pair A and 0.7 GiB more on pair B.

**One Spark** (`tp1`, 5,903 slots, server `170ec2c9f793bcc6`). `serve.sh` ends `speed.py` after 700 seconds, which on one Spark is before its long prompts. They are not measured here, with either server:

| Requests × prompt tokens | Python 1 | Python 2 | Rust 1 | Rust 2 |
|---|---:|---:|---:|---:|
| 1 × 55, first token | 825.0 | 826.7 | 827.1 | 825.4 |
| 1 × 55, tokens per second | 22.97 | 23.06 | 23.07 | 22.87 |
| 8 × 55, first token | 1,785 | 1,775 | 1,789 | 1,774 |
| 8 × 55, tokens per second | 58.18 | 58.58 | 58.16 | 58.35 |
| 1 × 1,166 | 6,525 | 6,504 | 6,593 | 6,562 |
| 8 × 1,186 | 12,646 | 12,681 | 12,684 | 12,658 |
| lowest available memory up to there, GiB | 2.88 | 2.83 | 3.72 | 3.79 |

These are medians of six runs, and they hide two things that only the single runs show:

- On another Spark the same image took 7.3 instead of 6.5 s for 1 × 1,166. The times come in two groups, and every second prompt was in the slow one. Two faults in how a prompt borrows memory from the expert slots, one of them only with the Rust server
  ([record](../2027-01-01-one-spark-prompt-loans/README.md)).
- In 4 of 18 groups of 8 × 1,186 all eight waited about 21 instead of 12.6 s: one request had the first step alone, 7 to 9 s, and the seven others came after it. With the Python server that happened in none of 12. 0077 and `scheduler/burst.py` were meant to fix it, **and did not**: with both, 2 of 6 groups were still split (19.3 and 22.6 s). The size that 0077 sends never reached the engine's loop: the receiving thread drops it when it makes a `Request` of the message, and the loop asked the wrong object and always got 0. 0080 keeps it. With it the engine waits for all that are announced, and the groups were still split: the server had announced 2 or 3 of the 8 (6 of 36 groups; without 0080, 5 of 18). It closed a group after 1 ms without an arrival, and requests that one client starts together arrive up to 3.1 ms apart. 0081 makes that wait go by what a split costs ([record](../2027-01-01-two-spark-lending/README.md)). With both in the image, 0 of 18 groups were late on one Spark and 0 of 18 on two.
- **That was true for a fresh engine only.** After other work 6 of 72 groups were late on one Spark, always at the same places. This cause is older than the Rust server: the 28 tokens that every chat starts with fell out of memory and were read back from the drive, and the step began without the requests that waited for them. Since image r11h 0 of 72 are late ([record](../2027-01-02-shared-opening/README.md)).

The engine sets the pace here, and the server's part disappears in it. After a restart with the Rust server the prompts on the drive are still there: `KV offload: 5536 blocks (1.2 GiB a node) kept from before the restart`.

### With the final image

Image r11h (`e27e27840c9`) against revision 9 with the Python server, 2 January, in turns on the same nodes. Revision 9 has
10,900 slots on two Sparks and 5,903 on one. First token in ms, decode in tokens per second. The long texts are a little
shorter with r11h (7,879 instead of 8,541 tokens, and so on), so only the short ones are compared:

| | Four Sparks, revision 9 | Four Sparks, r11h | Three Sparks, revision 9 | Three Sparks, r11h |
|---|---:|---:|---:|---:|
| 1 × 55, first token | 88.8, 89.5 | 85.9, 87.7, 88.0 | 106.8, 110.6 | 103.9, 105.2, 104.2, 106.9 |
| 1 × 55, decode | 88.82, 88.66 | 88.45, 88.57, 88.32 | 66.09, 66.70 | 66.74, 66.81, 66.72, 66.48 |
| 8 × 55, first token | 173.4, 172.9 | 159.4, 159.0, 159.4 | 197.5, 196.3 | 179.4, 181.2, 178.4, 181.1 |
| 8 × 55, decode | 257.76, 257.79 | 256.65, 256.66, 258.04 | 202.23, 202.93 | 204.36, 202.13, 202.77, 203.37 |
| 8 × 1,186, first token | 929, 931 | 881, 883, 880 | 1,302, 1,303 | 1,277, 1,279, 1,280, 1,281 |
| lowest memory on the head, GiB | 10.77, 10.75 | 11.50, 11.57, 11.54 | 8.77, 8.80 | 9.67, 9.67, 9.49, 9.48 |

Groups of eight get their first token 8 to 9% sooner, and the head keeps 0.7 to 0.9 GiB more. Decoding is the same on three Sparks;
on four, one request is 0.3% slower, about what two starts of one version differed by on two Sparks (46.94 and 46.78). Two Sparks were compared the same
way [above](#with-the-engine).

One Spark decodes at the same speed (22.6 and 58.0 tokens per second, against 22.6 and 58.1). One thing is later there: the first token of a single
short prompt right after long ones takes 564 to 572 ms on average with r11h, 578 with r11i and 571 with r11j, against 538 with revision 9. Part of it
may be the node (dgx4 is 1 to 3% slower than dgx3 with the same image). r11i and r11j were meant to fix it and do not. Three seconds after the long prompts
all versions are equal (373 to 396 ms).

The cause is a fault in that fix. The slots get the memory that they lend to long prompts back beside the next steps, as many parts as fit into a step's time, and the time
was taken from the 2 ms of sampling that follow each step of the model. So one part of 37 came back a step, and the next short prompt found 26 missing. With all of them back at once it
is as fast as revision 9 (685 ms in that run, against 685 and 696 with revision 9 and 713 and 716 with r11j). The correction is in image r11l ([record](../2027-01-02-late-first-token/README.md)).

### Image r11l

Three corrections after r11h, each with a record of its own. Against r11j, which differs from r11h only in two attempts at the first of them:

| | r11j | r11l |
|---|---:|---:|
| One Spark: first token of a short prompt right after long ones, two nodes, ms ([record](../2027-01-02-late-first-token/README.md)) | 716, 713 | 677, 685 |
| One Spark: 32 prompts, one a second, mean first token, s ([record](../2027-01-02-cached-first/README.md)) | 57.7 | 45.9 |
| Two Sparks: 24 prompts at once, mean first token, s | 9.45, 9.24 | 6.85, 7.01 |
| the same, prompts without a cached beginning | 9.41, 9.29 | 11.66, 11.92 |
| One Spark: memory that PyTorch holds unused, MiB ([record](../2027-01-02-allocator-gap/README.md)) | 295 | 105 |

Speed otherwise (one Spark, one start each; two Sparks, against r11j with a smaller memory reserve that was not kept):

| | one, r11j | one, r11l | two, before | two, r11l |
|---|---:|---:|---:|---:|
| 1 × 55, first token, ms | 861 | 831 | 145.0 | 144.2 |
| 1 × 55, decode, tokens/s | 22.75 | 22.87 | 46.08 | 46.09 |
| 8 × 55, decode, tokens/s | 57.95 | 58.17 | 138.57 | 137.31 |
| 1 × 1,145, first token, ms | 6,890 | 6,931 | 1,219 | 1,216 |
| 8 × 1,213, first token, ms | 12,493 | 12,506 | 3,134 | 3,136 |

All 85 answers are the same as with the earlier images, on one and on two Sparks. Least memory available under the same heaviest load on one Spark: 3.05 GiB with r11j, 2.77 with r11l,
both for about two seconds, when images come right before a long prompt. Over 99% of the time it was 3.07 and 3.13 or more.
On two Sparks it was 2.63 and 2.77 GiB in two starts of r11l, 2.90 with r11j under the same load, and 2.69 to 2.77 in four runs of earlier images.

**That is not memory that r11l takes.** `MemAvailable` leaves out what was freed and waits on the CPUs' own lists, and there was more of it at those moments. GiB:

| Lowest point of the same load | r11j | r11l |
|---|---:|---:|
| One Spark, available | 3.05 | 2.77 |
| with the lists | 3.17 | 3.21 |
| Two Sparks, available | 2.90 | 2.63, 2.77 |
| with the lists | 3.12 | 3.12, 3.10 |

On two Sparks the lists were fuller only on the head, in the 90 s after the first text of a million tokens, in both starts (430 and 438 MiB in the median, 348 with r11j).
What fills them there is not known: it is not that the engine empties them less often, which it did in none of the runs in that time.

Three and four Sparks, one start each, r11l against the runs of r11h (three) and r11j (four):

| | three, r11h | three, r11l | four, r11j | four, r11l |
|---|---:|---:|---:|---:|
| 1 × 55, first token, ms | 104.2, 106.9 | 106.6 | 86.5, 84.9 | 88.3 |
| 1 × 55, decode, tokens/s | 66.72, 66.48 | 66.59 | 88.02, 88.12 | 88.12 |
| 8 × 55, decode, tokens/s | 202.77, 203.37 | 204.00 | 256.1, 257.0 | 255.06 |
| 4 × 35,988 (r11h on three: 35,943), first token, ms | 9,610, 9,641 | 9,550 | 5,842 | 5,910 |
| least memory available on the head, GiB | 9.49, 9.48 | 9.50 | 11.40 | 11.02 |

All 85 answers are the same there too. 65 prompts of mixed length had no error on any of the four shapes.

**Recommendation:** the Rust server on every shape. One Spark gains 100 experts and two Sparks 750 half experts, for which the smaller server is
one reason of three ([memory](../../docs/memory-management.md)); three and four Sparks gain the sooner first tokens of groups.

Raw prompts on `/v1/completions` that are instructions, such as "Write a haiku about rain.", may give an empty text. That is the model:
without a chat around it the end of the text is its most likely next token (probability 0.10 and 0.54 for two such prompts).

**More expert slots with the memory.** On two Sparks the server's part, 0.75 GiB, would be 90 slots of 8.51 MiB. What limited the slots was another thing: PyTorch kept the blocks of every prompt length, 2.6 to 3.8 GiB under the heaviest load. Since they go back in time
([record](../2027-01-01-two-spark-prompt-cache/README.md)), 11,050 slots pass that load (`full.sh`: short and long prompts, a full context, requests after it, images) with 2.77 GiB or more available on both nodes of two pairs; before, 10,900 were the most. **A later run with the final image went down to 2.30 GiB**, under the 2.6 we ask for, so 11,050 is not safe as it was.
More slots come from memory that does nothing between long prompts. Two Sparks now hold 11,650 slots, and the last 400 lend their 3.3 GiB to long prompts and images ([record](../2027-01-01-two-spark-lending/README.md)). With 11,700 the least memory available under the heaviest load was 2.69, 2.67, 2.60 and 2.47 GiB in four runs; with 11,650 it was 2.72 and 2.77 GiB in two. One Spark holds 6,003 experts instead of 5,903.

**Answers.** 85 requests, greedy or seeded (`answers.py`): two starts of the same server give the same answers, all of them. Between the servers, on two and on four Sparks, these differ and nothing else:

- Tool calls that the token limit cuts off: the Rust server gives the call as far as it got, the Python server nothing when not streamed, or a stray `<` as text.
- `/v1/responses`: the Rust server fills in the `status` of the reasoning item.
- `created_cache_tokens` is 0 instead of `null`; a last space before the token limit is kept.
- Answers to images are worded differently (see the pixels above). Each server repeats its own.

**Counters.** Of the counters that Sonar and our scripts read, the Rust server lacks one, `vllm:tool_call_parser_invocations_total`, and nothing but a unit test reads it. It is not ported: when streaming it counts pieces of text, not calls.

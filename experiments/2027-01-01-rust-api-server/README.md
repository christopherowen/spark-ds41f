# vLLM's Rust API server instead of the Python one

Base: candidate 92, revision 9 (`87c073f40e1`), vLLM `770a0d5eab90` (v0.36.0). Status: in progress.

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
`serve.sh PROFILE OUT` is one start of the engine with `tp1` to `tp4`, `-python` or `-rust`: `answers.py` (every form of request,
greedy or seeded), `speed.py` (first token and decode, requests that start together) and the memory of every node. The Rust profiles
mount the server, `spark_ds41/supervise.py` and three changed Python files (`overlay/`) into the image of revision 9; `vllm/` has the same as patches.

## Our server patches

| Patch of candidate 92 | What for | With the Rust server |
|---|---|---|
| 0009, 0028, 0037, 0038 | the names `-weightless`, `-lite`, `-ultra`: marks, sampling defaults, effort, answer by that name, no forged marks | ported (0063) |
| 0009, 0037, 0038 | cached blocks of the names kept apart | was broken: the Rust server hashes prompts itself and knows no marks. Fixed in the engine (0068) |
| 0009 | keep-alives in streams | it has them, off by default; now every 15 s (0068) |
| 0014 | requests that arrive together at an idle engine | ported, without a change of the protocol (0065) |
| 0016 | usage in Anthropic's `message_start` | it has it |
| 0021 | `thinking_token_budget`, `repetition_detection` in every API | it has them; the Anthropic stop reason ported (0063) |
| 0022, 0055 | incomplete and cut-off tool calls | it has both |
| 0027 | special tokens spelled out in a client's text stay text | it has it |
| 0027 | tool namespaces | ported (0063) |
| 0029 | a limit on tool calls that are held back in silence | ported (0063) |
| 0039 | `thinking_mode` | ported (0063) |
| 0055 | `reasoning_content`; efforts `minimal`, `medium`, `ultra`; `thinking: {"type": ...}` | ported (0063) |
| 0040, 0057 | JSON objects and lists in tool arguments stream while they are written, if a grammar keeps them valid | ported for tools with `strict: true` (0070). With a forced call of another tool they come whole |
| `lite`'s thinking limit | 512 tokens | nothing to do: the engine keeps it |
| 0044 | images are resized while they are decoded | replaced: decoded whole and resized with the model's own arithmetic, at most 256 MiB at a time (0066) |
| 0049, 0050 | routes we do not serve | `/invocations` and elastic scaling are not there |
| 0034, 0054, 0061, 0062 | memory and speed of the Python server | not needed |
| `VLLM_MAX_IMAGE_PIXELS` | downscales images over 16.8 million pixels at decoding | the Rust server refuses to start with it; left out |
| counters | `vllm:spec_decode_num_draft_tokens_per_pos`, which Sonar reads | ported (0064) |
| CPU lists | the API server on its own cores | the Rust server had every core of the container; fixed (0068) |
| memory | Python: 0062 gives it back after a long request | the Rust server's allocator kept freed memory; now it gives it back at once (0068) |
| 0009 and the prompt | a response format's schema in the prompt, strict schemas refused as DeepSeek refuses them, `tool_choice: none` without tools, `</think>` for past turns without reasoning, no second blank line before calls, tools in front of the conversation | ported (0067) |
| numbers, tools without parameters | `1e-05`; no `"parameters": null` | the Rust server wrote `0.00001` and the `null`; now as DeepSeek's encoder (0067). The Python server still writes `null` for a missing description or parameters |

## What the first steps showed

**Prompts.** The Rust server gives the text of our Python encoder for 362 of 362 chats (`prompts.py`'s list, encoder and server on one x86 machine, 1 January). Before 0067, 108 of 285 comparisons on a Spark differed
(`receipts/node/prompts-before-the-prompt-rules.txt`); most of those only because the Python side of that run refused tools. The comparison of token ids on a Spark is repeated with 0067.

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

**Tests of the Rust tree with all patches:** chat 636, server 951, parser 749, command line 170 passed.

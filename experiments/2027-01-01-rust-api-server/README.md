# vLLM's Rust API server instead of the Python one

Base: candidate 92, revision 9 (`87c073f40e1`), vLLM `770a0d5eab90` (v0.36.0). Status: in progress.

## Question

vLLM has a second API server in Rust (`vllm-rs`, off by default, "experimental" in its README). Is it smaller and faster than the
Python server, for one to four Sparks? If it is, it becomes the only server for every shape, with no switch left behind.

## The one variable

The program that takes the requests. Engine, model, kernels and expert slots stay as they are, except where the memory that is
freed is turned into slots, which is measured on its own.

## Steps

1. Memory without an engine: `measure.sh` (both servers), `parent.py` (the Python process that stays beside the Rust server).
2. Prompts without an engine: `prompts.py` sends the same chats to both and compares the token ids.
3. Our server patches: what Rust has, what is ported, what is not needed.
4. Answers and speed with the engine, one to four Sparks.
5. Slots: the most that keep 2.6 GiB available on every node (`../2026-12-29-two-spark-memory-to-slots/after.py`).

`node.sh` runs 1 and 2 on a Spark. `options.json` is the command line of a served engine on four Sparks, with a local address.
`serve.sh PROFILE OUT` is one start of the engine with `tp1` to `tp4`, `-python` or `-rust`: `answers.py` (every form of request,
greedy or seeded), `speed.py` (first token and decode, requests that start together) and the memory of every node. The Rust profiles
mount the server and three changed Python files (`overlay/`) into the image of revision 9; `vllm/` has the same as patches.

## Our server patches

| Patch of candidate 92 | What for | With the Rust server |
|---|---|---|
| 0009, 0028, 0037, 0038 | the names `-weightless`, `-lite`, `-ultra`: marks, sampling defaults, effort, answer by that name, no forged marks | ported (0063) |
| 0009, 0037, 0038 | cached blocks of the names kept apart | was broken: the Rust server hashes prompts itself and knows no marks. Fixed in the engine (0067) |
| 0009 | keep-alives in streams | it has them, off by default; now every 15 s (0067) |
| 0014 | requests that arrive together at an idle engine | ported, without a change of the protocol (0065) |
| 0016 | usage in Anthropic's `message_start` | it has it |
| 0021 | `thinking_token_budget`, `repetition_detection` in every API | it has them; the Anthropic stop reason ported (0063) |
| 0022, 0055 | incomplete and cut-off tool calls | it has both |
| 0027 | special tokens spelled out in a client's text stay text | it has it |
| 0027 | tool namespaces | ported (0063) |
| 0029 | a limit on tool calls that are held back in silence | ported (0063) |
| 0039 | `thinking_mode` | ported (0063) |
| 0055 | `reasoning_content`; efforts `minimal`, `medium`, `ultra`; `thinking: {"type": ...}` | ported (0063) |
| 0040, 0057 | JSON objects and lists in tool arguments stream while they are written | not ported: they come whole. The answer is the same |
| 0044 | images are resized while they are decoded | replaced: decoded whole and resized with the model's own arithmetic, at most 256 MiB at a time (0066) |
| 0049, 0050 | routes we do not serve | `/invocations` and elastic scaling are not there |
| 0034, 0054, 0061, 0062 | memory and speed of the Python server | not needed |
| `VLLM_MAX_IMAGE_PIXELS` | downscales images over 16.8 million pixels at decoding | the Rust server refuses to start with it; left out |
| counters | `vllm:spec_decode_num_draft_tokens_per_pos`, which Sonar reads | ported (0064) |
| CPU lists | the API server on its own cores | the Rust server had every core of the container; fixed (0067) |
| memory | Python: 0062 gives it back after a long request | the Rust server's allocator kept freed memory; now it gives it back at once (0067) |

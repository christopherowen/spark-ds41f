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

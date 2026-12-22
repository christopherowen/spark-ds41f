# Run the shortest waiting prompt first

**Status: not built, not measured on a GPU.** Scheduler code only, no kernel or vLLM patch. Base commit: the cached follow-up fix (`db3e5253f94`), which supplies the uncached length this orders by.

**One variable:** the order of waiting prompts. It was arrival order.

## Why

The recipe prefills one long prompt at a time (`--max-parallel-prefills 1`), and only a prompt that fits in one chunk may pass a longer one. Among longer prompts, a 40,000-token prompt that arrives just after a 200,000-token one waits for all of it.

At 16,400 tok/s, if both wait together, arrival order gives first tokens at about 12.2 s and 14.6 s. Shortest first gives 2.4 s and 14.6 s: the mean falls from 13.4 s to 8.5 s, and the total work is the same. This is a calculation, not a measurement.

## Change

`_spark_order_waiting` sorts the first 16 waiting prompts by when each would finish if it had prefilled alone from its arrival: arrival time plus uncached tokens at 10,000 tok/s. Prompts that arrive together go shortest first. A later prompt can pass a 200,000-token prompt only if it arrives within 20 s of it, so no prompt waits forever.

- A prompt that is already prefilling is not interrupted.
- Requests that hold blocks, or wait for something, keep their places.
- Priority scheduling and vLLM's cache-aware window keep their own order.

## Costs

The longest prompt of a burst gets its first token later: it waits for every shorter prompt that arrives within its limit. Total throughput should not change.

## Checks

`tests/v1/core/test_shortest_prompt_first.py`: 8 tests with stand-ins for vLLM's queue. A real scheduler has not been tried.

## To measure

No suite mixes long prompts of different lengths, so it needs a new one: bursts of four cold prompts of 200K, 90K, 40K and 20K tokens in random order. Record the mean and the longest time to first token, and total prefill time. `screen.json` checks that ordinary traffic does not change.

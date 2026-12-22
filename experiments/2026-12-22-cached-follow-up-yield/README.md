# Let a cached follow-up go ahead of a long prompt

**Status: not built, not measured on a GPU.** Scheduler code only, no kernel or vLLM patch. Base commit: `ae48823b1e3`.

**One variable:** whether the scheduler counts a waiting prompt's prefix-cache hit when it decides if that prompt is short.

## The defect

`--prefill-yield short` lets a prompt that fits in one chunk run ahead of a long prompt's next chunk. Four checks in `scheduler/mixin.py` decide which waiting prompts are short, and all four skipped the prefix lookup when a KV connector was configured. The promoted recipe configures one (`SparkNVMeKVConnector`), so every waiting prompt was judged by its full length.

Take a 100,000-token follow-up with 98,000 tokens cached on the GPU, arriving while a 200,000-token prompt prefills. It needs a 2,000-token step, but it counted as long. The long prompt's chunk then took 18,432 of the 18,624-token budget every step, so the follow-up waited for the whole prompt: about 11 s at 17,000 tok/s, against about 1 s if it goes after the current chunk. These are calculations from the scheduler code, not measurements.

## Change

One helper, `_spark_waiting_computed_tokens`, replaces the four copies. It uses `get_num_cached_tokens`, vLLM's probe without side effects, which the CED prefix restore already extends. A connector can only lengthen the hit, so the local hit is a safe lower bound. Each request is looked up at most once a step, and a prompt that fits in one chunk is not looked up.

The long prompt still gets a chunk after yielding for `--prefill-yield-limit-s` (10 s).

## Limits

- A follow-up whose new tokens cross a multiple of 18,432 needs two chunks and still counts as long. For 2,000 new tokens that is about one in nine.
- A prefix that is only on NVMe is not counted.

## Checks

`tests/v1/core/test_waiting_prefix_hits.py` covers the checks with and without a connector. The connector case fails on the old code. It ran with stand-ins for vLLM. A real scheduler with a connector has not been tried.

## To measure

No suite sends this traffic, so it needs a new one: cache a 100K-token conversation, start a cold 200K-token prompt, then send the conversation's next turn 2 s later. Record the time to first token of both, over at least 10 pairs. `screen.json` checks that ordinary traffic does not change; its engine-step times would show the cost of the lookups.

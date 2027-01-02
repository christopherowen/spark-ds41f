# The order of waiting prompts: what the cache has does not count

Base: candidate 92 with image r11j (`fdfe60bce68`). Status: accepted. One and two Sparks gain, after two starts each; on four Sparks nothing changes.

## What was wrong

When more requests wait than there are seats, `_spark_order_waiting` lets the prompt go first that would be done first if it ran alone: arrival time plus time for the prompt. A test of vLLM's
`cache_aware_admission_window` ([settings](https://github.com/christopherowen/spark-ds41f/tree/exp/2027-01-02-engine-settings/experiments/2027-01-02-engine-settings)) showed that ours
does not favour conversations that go on from the cache, for two reasons:

- The cached part was taken off only for prompts longer than a chunk: 32,768 tokens on one Spark, 16,384 on two. A follow-up of 2,764 tokens with 2,756 in the cache counted as 2,764.
- The time was `tokens / 10,000`, the pace of four Sparks. One Spark needs 7 s for 1,150 tokens, not 0.1, so a later prompt could hardly ever pass.

## Change

The cached part never counts, and one and two Sparks have a small table of their own (`_PROMPT_ALONE_S`, measured 2 January). Three and more Sparks keep 10,000 tokens a second. A prompt can
still be passed only for as long as it could be prefilling itself, so none waits forever. vLLM's window has no such limit.

## One Spark

`waiting.py`, 8 seats, half of the requests with a cached beginning, seconds. Means, two starts each, on dgx4 and dgx3:

| | r11j | vLLM's window of 16 | r11l |
|---|---:|---:|---:|
| **24 at once** (three rounds): first token, all | 52.9, 55.0 | 37.1, 38.4 | 37.4, 36.0 |
| cached beginning | 52.5, 54.6 | 11.5, 12.9 | 12.4, 11.6 |
| new | 53.4, 55.4 | 62.7, 63.9 | 62.4, 60.4 |
| answer complete, all | 73.3, 75.6 | 65.5, 65.9 | 65.1, 62.2 |
| everything over | 102.9, 105.7 | 111.6, 111.7 | 110.0, 104.6 |
| **32, one a second:** first token, all | 57.5, 57.8 | 34.4, 36.3 | 46.0, 45.7 |
| cached beginning | 54.8, 55.1 | 7.5, 9.0 | 31.9, 32.5 |
| new | 60.2, 60.6 | 61.3, 63.6 | 60.2, 58.9 |
| answer complete, all | 83.2, 82.5 | 59.5, 61.7 | 71.0, 71.1 |
| everything over | 148.9, 149.6 | 144.0, 145.9 | 144.6, 146.6 |

With requests that come one after the other nobody pays: new prompts wait as long as before, cached ones 41% less, all together 20% less. In a burst all wait 32% less on average, but the new ones 13%
longer, and the whole takes 3% longer, while the mean answer is complete 15% sooner. The limit on passing costs part of the gain of vLLM's window, and is the reason why new prompts do not wait longer.

With free seats nothing changes: the order matters only for requests that wait.

## Two Sparks

The same test on dgx1 and dgx2 (`results/51`), in the order r11j, r11l, r11l, r11j. Seconds:

| | r11j | r11l |
|---|---:|---:|
| **24 at once** (three rounds): first token, all | 9.45, 9.24 | 6.85, 7.01 |
| cached beginning | 9.49, 9.19 | 2.05, 2.10 |
| new | 9.41, 9.29 | 11.66, 11.92 |
| answer complete, all | 14.04, 13.61 | 12.34, 12.76 |
| everything over | 21.4, 21.0 | 22.2, 22.5 |
| **32, one a second:** first token, all | 1.57, 1.48 | 1.48, 1.44 |
| cached beginning | 0.91, 0.67 | 0.75, 0.69 |
| new | 2.23, 2.29 | 2.21, 2.19 |
| everything over | 35.3, 35.0 | 35.0, 34.9 |

Two Sparks keep up with one request a second, so hardly any waits and the order makes no difference. In a burst all get their first token 26% sooner on average, the cached ones 78%, and the new ones 26% later;
the mean answer is complete 9% sooner and the whole takes 6% longer. That is the price of any order that lets the short ones go first, which is what ours was meant to do.

## Four Sparks

One start each, the same test. They have seats enough that hardly any prompt waits: 24 at once get their first token after 2.00 s with r11j and 1.98 with r11l
(cached 1.99 and 1.92, new 2.01 and 2.04), and everything is over after 6.10 and 6.21 s. One a second: 0.22 s with both.

## After long prompts, two Sparks

The first token of a short prompt right after long ones is the same there: 174 and 178 ms with r11j, 179 and 181 with r11l, where single values go from 154 to 216.

## Tests

`test_shortest_prompt_first.py`: with the old code 9 of 17 fail, five of them only because the function for the time is new, and the four that check the order because the order was wrong. With this
one all pass; 190 tests of the scheduler passed.

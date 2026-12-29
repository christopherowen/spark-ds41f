# Get the next turn of a conversation ready while the person reads

Status: parked on 2026-12-29 before any code or run. This is what was found by reading and from recorded boots, and the test that comes first.

Base: `exp/2026-12-29-proven-for-candidate-91`.

## Why

**The wait of a returning conversation depends on how many of its tokens are new, not on how many are saved.** One Spark, the next question sent at once, from the four boots of
`2026-12-28-shared-kv-blocks` (branch `exp/2026-12-28-shared-kv-blocks-no-memory`, `results/dgx2`):

| New rows | When this happens | Requests | First token, median (range) |
|---|---|---:|---|
| 2 to 3 | the same request again | 60 | 146 to 205 ms (91 to 270) |
| 13 to 17 | a short question after an answer | 142 | 677 to 982 ms (329 to 1,170) |
| 77 to 79 | the rows since a saved end | 8 | 1,870 ms (1,719 to 2,240) |
| 134 to 377 | the conversation left memory, whole blocks on the drive | 8 | about 5 s (3,981 to 5,991) |

With 13 to 17 new rows, 1,047,004 saved tokens took 977 and 987 ms, and 84 saved tokens 712 to 1,067 ms.

**With thinking on and no tools, the whole last answer is new in the next turn.** The template (`vllm/tokenizers/deepseek_v41_encoding.py`, `drop_thinking`, on unless tools are given) leaves the reasoning
out of the history. The prompt of the first turn ended with `<think>`; in the next turn `</think>` stands there, and the answer follows directly. So the answer's rows of the first turn, which came
after the reasoning, do not fit, and the engine computes the answer again. Thinking is on when a request does not say otherwise (`deepseek_v41.py`). The number of new rows is the length of the
**answer**, not of the reasoning.

Read in the code, not yet seen with a count of cached tokens. Prompts of 400 to 3,500 tokens take 6.8 to 8.0 s to their first token on one Spark (`2026-12-28-one-spark-gains`, `results/stack/base-2`), so an answer of a few hundred
tokens should cost the next turn 4 to 7 s. That is an estimate.

## Idea

After an answer the engine knows the history as the template will give it. It computes these rows while nothing else runs. The next turn then brings only its question.

- **Which text:** the API server renders the history twice with the finished answer and two different next questions. What both have in common is what the next turn must begin with, whatever is asked. If the
  rows in memory already cover it, there is nothing to do: with thinking off or with tools, that is the usual case. If the client sends another history, the work is unused and nothing is wrong, because blocks
  are found by their tokens.
- **Requests go first:** the work is given up when a request arrives.
- **Same numbers:** the next turn then goes on from cached decoder rows, as every turn after an answer without reasoning does today. It sees its whole window, where a turn computed in one piece starts its last 128 rows afresh. So the answer can differ from today's, towards the model's own
  arithmetic (`2026-12-29-prompt-against-decode`). This has to be shown, not assumed.

## Open

- Memory: only free blocks, or those of the version with reasoning, which nobody asks for again. No other conversation may leave memory for it.
- Experts: what the work reads takes the place of others. Whether the next answer is slower for it has to be measured to its end, not only to the first token.
- A step of a few hundred rows takes seconds on one Spark. How soon a request can interrupt it: only between two pieces of the prompt, or between layers, as long prompts already allow.
- Two, three and four Sparks: not calculated. There the same rows take much less time.

## First test, without a change to the engine, 5 to 7 minutes in a boot of one Spark

1. Answers of about 100, 300 and 1,000 tokens. Each next turn once with and once without the prepared history, at least five of each, in changing order. The client prepares it: `/tokenize` with the history and two different questions,
   the common part to `/v1/completions` with `max_tokens` 1 and the same `cache_salt`.
2. Report the first token, the new rows, the bytes read from the drive, the speed of the whole next answer, and whether it is the same.
3. A question that arrives while the history is being prepared, and a second conversation that is answered meanwhile.

## Cluster shapes

- **Acts on:** every shape; nothing in it depends on the number of Sparks.
- **Measured on:** none.
- **To test:** one Spark first, where the wait is longest.

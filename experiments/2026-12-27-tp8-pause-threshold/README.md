# A pause threshold of 8,192 tokens on eight nodes: measured, not adopted

Base commit: `408d19a2` (candidate-90). Measured on 2026-12-27 on eight DGX Sparks behind one switch, driver 620.73.04, kernel 7.0.0-1028.

**Result: the reader of a short new part waits less, and the streams beside it pay more than we want. We keep your 4,096.** With eight streams writing, a new part of 4,300 to 8,000 tokens gets its first token 15 to 32% earlier after a cached history of 40k tokens, and 0 to 28% earlier after one of 60k. The streams then stop once for 0.46 to 0.72 s, where their longest gap was 0.12 to 0.37 s. At 6,000 and 8,000 new tokens they also lose 25 to 37% more tokens while the part is read. The answers are the same.

## Why

An agent sends its history again with a new part, often a tool result. The history comes from the prefix cache and only the new part is read. A chunk of 4,096 tokens or more is cut at layer boundaries and pauses seven times for the other streams. Beside eight streams that makes a step: 3,900 new tokens wait 0.52 s for the first token and 4,300 wait 0.82 s.

Chunks end at multiples of 32,768 tokens of the whole conversation. So a new part is one chunk when no such multiple falls inside it, and two when one does. We measured both.

## Change

```json
"scheduler": {"prefill_layer_segments": {"min_tokens": 8192}}
```

`candidate.json` is that overlay on the candidate-90 `tp8-switched`. **The number also decides which prompts count as short.** With 8,192, new parts of 4,096 to 8,191 tokens pass a long document and run in its pauses. We did not measure that.

No code changes, and we do not propose the number for `config/cluster.json`.

## What ran

Both arms are candidate-90 with the even expert split (#1519). `base.json` lists our site's settings.

- **Before:** your scheduler and `min_tokens` 4,096.
- **After:** `min_tokens` 8,192 and the scheduler of #1522, which we have withdrawn since. That one gives a second step a pause only to prompts with more than 32,768 new tokens, so every new part here gets one step, as in yours.

One boot an arm, not A-B-B-A, about an hour apart. No other GPU job ran during either.

**A second boot with 4,096** at 17:45 ran the history of 40k once more, again with your scheduler. Its first tokens are within 4.4% of the "before" boot at all seven sizes and its longest gaps within 0.03 s, with the same answers. Against it 8,192 changes the first token at 4,300, 6,000 and 8,000 by -32%, -21% and -16%.

Our nodes served with 8,192 from 12:58 to 17:42 on 2026-12-27, and with 4,096 before and since. The branch of #1522 was written in between, so its record still says that our engine has 8,192.

In each run a conversation has a cached history of about 40k or 60k tokens. Eight streams write long stories. New parts of 3,000 to 24,000 tokens arrive one after another in a mixed order, eight times each, at `T=0` with fixed texts. At 60k a multiple of 32,768 falls 6,144 tokens after the history, inside every new part of 8,000 and more. At 40k none does up to 24,000. The 40k case is the more common one: a multiple falls inside 8,000 new tokens about one time in four.

```
python3 client.py --url http://127.0.0.1:PORT --model SERVED_NAME --history 39820 --out 40k.json
python3 client.py --url http://127.0.0.1:PORT --model SERVED_NAME --history 60000 --out 60k.json
```

39,820 instead of 40,000 leaves no more than a few uncached history tokens to read. `client.py` is an English copy of the script we ran: against a stand-in server both send the same requests and get the same answers.

## Results

Medians of eight repeats. "Tokens the streams lose" is what the eight streams together did not write until the first token came, against their rate with no new part beside them in the boot before (365 tokens/s at 40k, 377 at 60k).

**History 40k, no multiple of 32,768 inside the new part**

| New tokens | First token, 4,096 | 8,192 | Change | Longest gap in a stream, 4,096 | 8,192 | Tokens the streams lose, 4,096 | 8,192 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,000 | 0.43 s | 0.43 s | +0% | 0.33 s | 0.34 s | 104 | 113 |
| 3,900 | 0.52 | 0.53 | +1% | 0.42 | 0.42 | 139 | 152 |
| 4,300 | 0.82 | 0.56 | **-32%** | 0.15 | 0.46 | 144 | 152 |
| 6,000 | 0.88 | 0.70 | **-21%** | 0.13 | 0.58 | 158 | 207 |
| 8,000 | 0.98 | 0.83 | **-15%** | 0.12 | **0.72** | 200 | 249 |
| 12,000 | 1.14 | 1.16 | +2% | 0.15 | 0.15 | 253 | 250 |
| 24,000 | 1.69 | 1.69 | +0% | 0.23 | 0.23 | 455 | 464 |

**History 60k, a multiple of 32,768 after 6,144 new tokens**

| New tokens | First token, 4,096 | 8,192 | Change | Longest gap in a stream, 4,096 | 8,192 | Tokens the streams lose, 4,096 | 8,192 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,000 | 0.45 s | 0.45 s | +0% | 0.33 s | 0.34 s | 118 | 114 |
| 3,900 | 0.52 | 0.53 | +2% | 0.42 | 0.42 | 142 | 147 |
| 4,300 | 0.81 | 0.58 | **-28%** | 0.12 | 0.46 | 126 | 164 |
| 6,000 | 0.95 | 0.86 | -10% | 0.20 | 0.55 | 169 | 232 |
| 8,000 | 1.02 | 1.02 | +0% | 0.37 | 0.54 | 232 | 289 |
| 12,000 | 1.53 | 1.34 | -13% | 0.12 | 0.57 | 296 | 406 |
| 24,000 | 2.10 | 1.99 | -5% | 0.19 | 0.55 | 519 | 565 |

3,000 and 3,900 tokens are read in one piece in both arms. Their first tokens agree within 2% and their lost tokens within 10%. The two boots with 4,096 differ by up to 4.4% and 11%. Smaller differences than that mean nothing.

An earlier boot with 8,192 gives the same first tokens within 3.5% at every size where no chunk pauses. It ran an earlier form of #1522 with two steps a pause, so its other sizes do not compare. `runs/trial.json` has every reading of the four boots.

## What the streams pay

- **One long stop instead of seven short ones.** The median of the longest gap is 0.72 s for 8,000 tokens. The longest single gap is 0.85 s (12,000 at 60k), against 0.69 s with 4,096.
- **More lost tokens.** 8,000 new tokens at 40k cost the eight streams 49 tokens more, about six each. The worst is 12,000 at 60k with 110 more. The rate with nothing beside the streams was lower in the 8,192 boot at 60k (332 and 365 tokens/s, against 377). With the rate of its own boot in each arm the streams still lose more at 4,300 to 12,000 there, and about the same at 24,000.
- **A lower rate over the whole run,** 202 tokens/s against 224 at 40k and 202 against 237 at 60k. Part of this is that the new parts follow each other faster.

## Marks

**We had set no mark for the gain against one step a pause.** We chose 8,192 when our engine still ran two steps, where it brought the first token 32 to 60% earlier, against a mark of 30%. Against your scheduler only 4,300 tokens after 40k would reach that mark.

Set before the "after" boot, and all met (one more was about the rule of #1522):

- 3,000 and 3,900 within 10% of the earlier boot, or the run is invalid;
- the sizes read in one piece within 10% of the earlier boot;
- 12,000 at 40k and 24,000 at most 10% later than with your scheduler;
- the longest gap in a stream at most 0.85 s, median of the repeats;
- the same answers.

**The limit for the gap was 0.65 s at first.** We raised it to 0.85 s before we measured 8,192 for the first time, when we worked out from 3,000 and 3,900 tokens that 8,000 in one piece must stop the streams for about 0.8 s. The 0.72 s is over the first limit. The marks are met and we still do not keep the number: they had no limit for the lost tokens, and against your scheduler the gain is about half of what we chose it for.

## Not measured

- A second boot at 60k, or a second one with 8,192 and one step a pause at 12,000 (40k) and 24,000 new tokens.
- A new part of 4,096 to 8,191 tokens beside a long document, which it would pass.
- Fewer or more than eight streams, several new parts at once, other node counts, Sonar.
- A threshold between 4,096 and 8,192. With 6,400 the gap should stay near 0.6 s, but 8,000 new tokens at 40k would pause again, as with 4,096.

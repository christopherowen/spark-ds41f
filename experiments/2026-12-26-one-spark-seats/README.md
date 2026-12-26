# Eight requests at a time on one Spark

Base commit: `455d7bf5afa` (`exp/2026-12-26-draft-row-price`), profile
`experiments/2026-12-26-draft-row-price/tp1-32k.json`.

`tp1` runs 4 requests at a time, so of eight that arrive together four wait until one of the first is
done. One variable: `sizing.max_num_seqs` 4 to 8. The graphs of 28 to 48 rows need about 0.4 GiB, so
24 slots go, and the token budget grows by 24 rows, which keeps the prompt chunk at 32,776 tokens.

The first boot (`seats-8`, commit `12410a4f0f9`) held 5,376 slots, 24 under the combined profile of that
commit. That profile went to 5,370 after it, so that the slots in prompt memory come back after a long
prompt, and this one to 5,346.

## Runs

Eight requests at once, 256 output tokens each, temperature 0. Base: `final-f1` and `final-f2` of the
read options, 4 seats. `seats-8` ran one and four streams first, `seats-8b` (`a59e866f6ad`) four long
prompts and then four streams.

| | 4 seats (f1, f2) | 8 seats (`seats-8`, `seats-8b`) |
| --- | ---: | ---: |
| prose, mean first token | 26.3, 26.6 s | 7.4, 7.3 s |
| prose, last first token | 56.3, 53.1 s | 7.4, 7.3 s |
| prose, decode of all, tok/s | 24.78, 24.64 | 26.61, 26.50 |
| code, mean first token | 28.0, 26.8 s | 6.3, 6.3 s |
| code, last first token | 61.0, 54.9 s | 6.3, 6.3 s |
| code, decode of all, tok/s | 21.55, 21.66 | 21.86, 22.76 |

Fewer requests lose nothing: `seats-8` decodes 17.00 and 21.82 tok/s with one stream (prose, code) and
26.11 and 26.20 with four, against 16.92, 21.81, 26.12 and 26.27 of the combined profile with 4 seats.
All answers are the same.

Long prompts (`seats-8b`): 15.52 s for 26,144 tokens and 43.09 s for 116,869, as with 4 seats. The
slots in prompt memory came back after them; 3.47 GiB were available at the least. Four streams right
after the prompts decode at 24.98 and 25.11 tok/s, below the 26.1 to 26.2 without prompts before: the
slots then hold the prompts' experts. `combined-c2` ran a pass with one stream in between.

## Conclusion

Keep 8 seats. Not promoted: the profile here holds everything that was kept on one Spark.

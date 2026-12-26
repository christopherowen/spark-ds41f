# Eight requests at a time on one Spark

Base commit: `455d7bf5afa` (`exp/2026-12-26-draft-row-price`), profile
`experiments/2026-12-26-draft-row-price/tp1-32k.json`.

`tp1` runs 4 requests at a time, so of eight that arrive together four wait until one of the first is
done. One variable: `sizing.max_num_seqs` 4 to 8. The graphs of 28 to 48 rows need about 0.4 GiB, so
24 slots go, and the token budget grows by 24 rows, which keeps the prompt chunk at 32,776 tokens.

The first boot (`seats-8`, commit `12410a4f0f9`) held 5,376 slots, 24 under the combined profile of that
commit. That profile went to 5,370 after it, so that the slots in prompt memory come back after a long
prompt, and this one to 5,346.

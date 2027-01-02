# Groups of eight that one Spark still split: the opening that every chat shares

Base: `exp/2027-01-01-candidate-92-rust-server` at `a4308b61ddb`, image r11g. One variable: how the table of saved
ends (`model/saved_ends.py`) treats an end that many prompts continue from. It has nothing to do with the API
server: the code is in candidate 92 since "Keep the ends of finished conversations on the drive".

## What happened

Eight requests that start together at an idle engine should share its first step. With patches 0080 and 0081 of
[the Rust server](../2027-01-01-rust-api-server/README.md) they did in a fresh engine, 0 of 108 groups late. After
other work (85 answers, `speed.py`) one Spark split the same groups on both nodes: the ninth of the first round, the
third and sixteenth of the second. Those requests got their first token after 20 to 28 s instead of 12.4.

`overlay/skips.py` of that record logs why the planner passes over a request. In all late groups it was ours: an end was being
read from the drive. Three things came together:

1. Every chat starts with the same 28 tokens. The end of an earlier short prompt holds them, and every new
   prompt continues from it.
2. Such a hit refreshed only the blocks it copies. The decoder rows of that end are not among them, because a
   longer prompt rebuilds its own. They grew old, were reused, and then the whole end counted as gone.
3. Each waiting request read its own copy. A read takes 4 to 8 ms, but the step began with those that were ready.

It saved 28 tokens of 1,000 and cost 7 to 15 s.

## What changed

- A hit keeps every free block of its end fresh, not only the ones it copies.
- Requests that wait for the same end share one read.
- An engine with nothing to run starts the reads of all waiting prompts before it admits any of them, and then
  admits them together. It waits for at most 50 ms (`TOGETHER_S`). Chats with an end of their own on the drive
  would split a group just the same.

`test_ends_on_drive.py` has five tests for it. The two for the first two points fail without the change.

## Result

One Spark, 2027-01-02, `answers.py`, `speed.py`, then `bursts.py` twice, on dgx3 and dgx4:

| | Late groups | Last first token, median | Lowest memory, GiB |
|---|---|---:|---:|
| r11g (run 31, with the logging planner) | 6 of 72, on both nodes at the same places | 12.3 to 12.4 s | 3.20, 3.32 |
| r11h (run 32) | 0 of 72 | 12.3 to 12.4 s | 3.42, 3.32 |

All 85 answers are the same as before, on one and on two Sparks. Speed is the same. The package tests of the image pass.

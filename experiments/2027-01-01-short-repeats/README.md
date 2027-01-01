# Why do repeated prompts sometimes arrive in separate groups?

Base `27ac0fb9353bb75ec6f557bd417147266b9a7c9f`, the repaired 2,048-entry arm of the
[capacity sweep](../2027-01-01-saved-end-capacity/README.md).
Compare short exact repeats at 256, 2,048 and 2,304 entries. Keep the 231-token
prompt length, a shared 200-token opening, one cache namespace, 96 returns
and a four-token answer. Keep scores and timing requests separate.

Separate the scheduler work done once per request from the effect of running
four clients in a closed loop. A client starts a replacement as soon as its
previous request finishes. A split can therefore persist. Classify first-token
and completion arrivals by time gap and check for the same result at 2, 5 and
10 ms. Those arrivals are client observations. Verify scheduling with actual
engine traces and compare deliberately grouped and staggered traffic.

Use the actual SavedEnds methods with the [simulated block pool](../2026-12-31-more-saved-ends/table.py)
for the isolated CPU costs. Each run times the newest 96 prompts three times
with new Python integer objects. A duplicate answer should never issue a
drive write. Record the find, the two saves and the final check for drive work.
The numbers describe this CPU path. They do not measure model inference.

```sh
python3 -B experiments/2027-01-01-short-repeats/cost.py 256 2048 2304
```

Test one cause at a time. First check whether indexing identical tokens
avoids the table walk at save time. Check lookup and per-request drive
bookkeeping separately, retaining only changes with measurable benefit.
Preserve selection order for partial hits, multimodal boundaries, replay
floors, adapters, cache salts, invalidation, recovery and slot lifetimes.
Do not change the draft policy or add an admission delay to make a run faster.
Require unchanged tokens and selected scores for comparable histories. Compare
the final implementation with a repaired 256 control on two independent
boots. Require the mixed-chat benefit to survive with no material loss in
short-repeat or new-prompt latency, throughput, memory safety or energy.
Keep split and grouped runs, including unfavorable cases.

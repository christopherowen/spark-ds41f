# Sixteen requests at a time on one Spark, with the same number of expert slots

Status: written; no boot has run yet.

Base: `f831b3ab4f1` (`exp/2026-12-29-slots-leave-room`, round seven with 5,927 slots). Branch: `exp/2026-12-29-sixteen-requests`. The one variable: `sizing.max_num_seqs`, 8 or 16; the token budget
grows by 48 rows with it, which keeps the prompt chunk.

## Question

`2026-12-28-one-spark-16-seats` compared 8 and 16 requests at a time and left one Spark at 8: sixteen requests together were 5% slower, eight 1 to 4%. But 16 had 48 expert slots fewer, to pay for the graphs of the larger
steps. A short question behind eight long answers had its first token after 3 s instead of 209 s. Round seven frees memory, so both can have the same slots. What does 16 cost then?

## Rule, written before the first boot (29 December, 07:40 UTC)

- **16 comes in if,** in both boots, one and four requests are not slower than in both boots with 8, the answers are the same, and the lowest available memory stays at 2.6 GiB or more.
- If only eight requests or more are slower, the numbers go to the owner together with the wait of the short question: that is a choice, not a result.
- All 5,927 slots must have their memory in both arms (`_take_memory_back` in the log); otherwise the pair does not answer the question.

Expected: one and four requests equal within 0.5%. The larger graphs take about 0.4 GiB; about 4.3 were free after the start with 8, and the slots leave 3.5.

## Commands

    visit.sh HOLDER END        # four boots: seats-8-1, seats-16-1, seats-16-2, seats-8-2, about 80 minutes

The client is the one of the earlier comparison: one, four and eight requests of prose and of code, sixteen of both, and a short question 15 s after eight answers of 600 tokens have started.

## Cluster shapes

- **Acts on:** one Spark with 64 KiB pages; it is a profile setting. The profile for 4 KiB pages is not touched.
- **Two to eight Sparks:** have their own numbers of requests; nothing changes.

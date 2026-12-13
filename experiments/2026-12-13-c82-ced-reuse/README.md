# CED prefix reuse on TP4

Base e778d7ba45eaed25f90ed1052dc89310c6133a25, candidate-82 r20, 1017.
The target is the saved 1126 TP4 ring, 64 KiB, 32K repeated-prefix time
of 203 ms or faster on both boots, with the same cold, decode and
mixed workload performance floor and exact candidate r20 scores.
A warm win alone cannot qualify this change.

Keep the existing 2,560-token reconstruction policy on a miss. Test one
change first. At a compatible prefix, reuse an aligned tail of completed
decoder and draft pages in the ordinary KV pool, subject to normal
eviction. Require all groups and a valid computed history. Do not retain
requests or fix pages in memory.

Use the pinned Sonar client. Compare identical prompts, actual hits,
divergent tails, cache isolation, eviction and concurrent requests with
r20. Include the 128 and 2,560 boundaries, block boundaries, the 32K
prefix workload and long contexts. Reject any numerical difference.
Keep unqualified code out of the candidate. Keep results and errors
from failed attempts.

## Depth experiment

Relative to 9908cb59262, vary only the number of rows evaluated by later
layers of an ordinary single final prefill. Keep layer 20 global KV and
candidate storage intact. At each subsequent index-source group, use
trailing views of the original request's metadata and carries. Compute
2,560, 2,048, 1,536, 1,024 and 512 rows at most. Each group consumes
four 127-row lookbacks. The last group must have at least 509 inputs to
preserve the last output and 128 live KV inputs. Keep streaming, scoring,
recovery, pipelined, looping and mixed paths on their original geometry.
Reject a change in exact reported scores on any retained input. Compare
against both 1126 and the prior boot with prefix restoration alone.

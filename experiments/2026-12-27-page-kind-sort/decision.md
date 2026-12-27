# Decision

Status: **retain, proposed for the next candidate**

- It meets the criterion set in advance: on `tp4-ring` both boots with the sort beat both without it on one-stream decode and on prefill ([table](runs/tp4-ring/table.txt)), and nothing is slower on both boots.
- The gain is small: 0.6 to 1.0% with one stream, 0.6 to 1.8% in prefill, 0 to 0.3% with eight streams. On `tp2-switched` one stream gains 0.4 to 0.7% ([table](runs/tp2-switched/table.txt)).
- It costs about 2 s at each start and nothing while serving. The image does not change, and the answers are identical.
- It works with 4 KiB and 64 KiB pages ([64 KiB](runs/), files `64k-*`). In the memory timings it brought every node to its fast level each time, while the cleanup alone did so only sometimes.
- A failure is a warning, never a refused start.

Not covered: one Spark, more than eight streams, and memory as a day of production leaves it. The timings used memory scrambled on purpose.

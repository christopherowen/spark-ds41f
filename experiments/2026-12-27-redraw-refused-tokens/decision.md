# Decision

Status: **promote** the shard mask for grammars on shapes with more than one rank (recommended; the
owner decides). It is not merged and in no candidate.

- On four switched Sparks a step with a JSON schema on every request is 2 to 3 ms shorter at eight
  streams and 5 ms (3%) at 32, on both candidate boots against both base boots
  (`runs/tp4-boot1.txt`, `tp4-base-b2.txt`, `tp4-mask-b1.txt`, `tp4-mask-b2.txt`).
- Every reply is the same token for token (`runs/replies.json`).
- It is the only path there; the code has no switch.

Not adopted:

- **One Spark.** The shard mask was 0.1 to 0.2 ms slower in sampling (`runs/tp1-mask-b1.txt`,
  `tp1-mask-b2.txt`), so one rank keeps the old path.
- **Drawing first and redrawing refused rows.** For grammars the mask on the shard makes it
  unnecessary. For `top_p`, `top_k` and `min_p` on most of a batch the sampling costs 1 to 4 ms more
  on four Sparks, which the step time does not show. Not built.

Next lever, larger than this one: the wait for the grammar's bitmask on the management network, about
10 ms of a step with 32 schemas on these nodes. Of 191 rows a step sends to each rank, 19 are
distinct and almost none are new.

Open: the ring, two and three Sparks, and the 64 KiB kernel were not run, and neither was the final
commit on four Sparks (it adds one check of the number of ranks to the measured code).

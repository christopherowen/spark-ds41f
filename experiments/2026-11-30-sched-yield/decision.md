# Decision

Status: **promote** (on the spark-eb1a site, at the 8,192 tier; for this repository the owner decides)

The patch does what it says and costs what it says. Beside a 131K prefill the worst decode wait
falls from 1.81-2.03 s to 0.72-0.96 s at the 4,096 tier (1.06-1.18 s at 8,192) and the decode
step p90 from 1.8 s to 0.60-0.64 s (1.00-1.04 s); the price is the long prefill itself under 3,
11 and 15 decode streams, -30 / -37 / -41 % at 4,096 (-13 / -16 / -18 % at 8,192). Everything
else is the base's: solo prefill, the engine grid, `c8`, `c16`, `single-stream c1` and the
sampled rows read `same` on two boots; temperature-0 output is bit-identical to the base's on
two boots; the release tests pass in the image (12,100 passed, 356 skipped, 0 failed).

Evidence (both records on fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`, with their
receipts; not in this pull request):

- `../2026-11-30-sched-yield-screen/README.md`: the bind-mount screen on the production image,
  two boots against both boots of the record (2026-11-30).
- `../2026-12-01-sched-yield-qual/README.md`: the three gates, the 4,096 and 8,192 tiers, the
  same-day control, the 8,192 reference; raw receipts under its `receipts/`, the reference runs
  under its `reference-1129/` and `reference-8192/`.
- The observed regression is the designed one: the stall rows' prefill under decode (`worse` on
  the three rows beside the three `better` decode-wait rows).

Not decided here: the tier. The site serves 8,192 (a shorter wait for a smaller loss on the long
prefill); with the variable unset the patch is the 4,096 tier the screen measured.

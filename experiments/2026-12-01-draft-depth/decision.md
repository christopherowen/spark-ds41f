# Decision

Status: **retain as a registry fix; the draft depth stays 5**

The patch does what it claims: with its `confidence.py` bind-mounted on the site's image, draft
depths 2 and 3 boot and serve (no `KernelNotPreparedError`; the startup warm-up completes on every
boot), and depth 5 declares exactly the two calls it always did, by test. It is what let the
screen run without an image, and it belongs in the series for that: any other depth a site
configures today dies at its first draft.

Neither shallower depth is worth serving on this workload (`../2026-12-01-draft-depth-screen/`,
fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`):
both boots of each depth read the same, and every point moves the wrong way. Depth 3: 129.96 ms
at `c16 k=16` (-2.1 %) for 263.9 tok/s (-2.2 %), 85.4 ms at `c8 k=8` (-3.9 to -4.0 %) for
204.2-204.5 tok/s (-2.5 to -2.6 %), 25.9 ms at `c1` (-6.1 %) for 86.2-86.3 tok/s. Depth 2:
122.3-122.5 ms (-7.7 to -7.9 %) for 255.8-256.1 tok/s (-5.1 to -5.2 %), 81.9-82.0 ms (-7.8 to
-7.9 %) for 198.0-198.4 tok/s (-5.4 to -5.6 %), 24.4 ms (-11.5 to -11.6 %) for 83.2-83.3 tok/s
(-4.3 to -4.4 %). No point meets its break-even step: acceptance per position is what the
break-even expected, so a stream loses 4.4 % (depth 3) to 12.4 % (depth 2) of its tokens a step,
and the step saves less, because what it saves tracks the verified rows the drafter sends the
target (the MoE grouped GEMM's cost per row), not the drafter's iterations.

Evidence: `../2026-12-01-draft-depth-screen/README.md` (the same fork branch; not in this pull
request) and its `receipts/` (four boots, every run, the restore). Observed regression: none at
depth 5 (the patch's own tests); the depths 2 and 3 themselves, above.

# 2K expert output and rank assembly

Base 9b7c348ffdf2d91a83309650e3da1ad81522028e on the performance
branch. Follow up [the previous short run](screen.md). Hold CED at
2,560 and keep the same TP4 ring, image, model, precision, batch settings,
128-row expert tiles, eviction policy and ten 512-column sends.

Cross two factors in one diagnostic boot. Compute one, two or four
independent 128-column down projection tiles per launch, followed by
one ordered reduction over those columns. Reuse a view of the existing
scratch allocation. For the other factor, read the local slot from
the send tensor and the three peer slots from the receive tensor,
directly into the four original rank positions. This permits a single
receive buffer on the exchange stream. Wait for its work before
releasing any sends. No additional cache or buffer survives the forward.

Run only the exact short probe and the existing three-request 2K
Sonar screen per policy. Compare against the saved 1209 reference.
Keep the 1,280-column route above 2,048 rows. The [offline test](test_span.py)
checks generated launches and simulates assembly across all four ranks,
including padding, subsequent buffer reuse and special BF16 bit patterns.
The offline simulation cannot qualify the live transport or GPU math.

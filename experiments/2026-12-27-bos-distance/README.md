# Does the BOS collapse need BOS within 128 tokens?

**Question (owner, 2026-12-27):** new reports say the BOS problem happens only on shorter text. Is that true for
our engine, and would it let the fix (hold a sampled token one step, reject it if it is a sink) cost less?

**Hypothesis.** On DeepSeek-V4.1-Flash-1214 a position's prediction turns into the BOS-only prior only while the
BOS that starts the sequence is inside the 128-token sliding window, so at a distance of at most 128 or 129.
One flat position past that, in ordinary or in repetitive text, falsifies it as a rule for skipping the check.

**Variable.** None in the engine: the r6 image unchanged ([tp1.json](tp1.json)), read through requests. Base commit
425c63ad722. One Spark (sp3), so nothing else is taken.

**Runs.** [probe.py](probe.py): `sweep`, `scan`, `live`, `ttft`; outputs in [runs/](runs).

Results: pending.

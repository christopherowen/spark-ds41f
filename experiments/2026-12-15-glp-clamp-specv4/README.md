# GLP spec v4 half space clamp reader support

Base commit: 585cf27ce (tag spark-ds41f-1214).

One variable: the GLP reader and TileLang kernels learn the spec v4
glp.clamp key. Nothing else changes. Files without the key compile the
same scale expression as before (alpha times the raw dot product); a
file declaring glp.clamp = "relu" compiles the clamped variant, where
the coefficient is max(dot minus tau, 0) with tau from glp.clamp_tau
(default 0), computed in FP32 before the subtraction, per
msuiche/weightless docs/spec/GLP.md (spec v4, PR #38 there).

Why: the unclamped projection subtracts alpha times the dot product at
every steered layer. A token whose stream points away from the refusal
direction has a negative dot product, so the subtraction adds the
direction at full strength. On benign traffic roughly half the tokens
at a steered layer are pushed the wrong way. Clamping is the spec
author's fix and costs one max per layer.

Commands:

    git checkout 585cf27ce
    # apply this branch
    python3 -m py_compile packages/spark_ds41/spark_ds41/model/glp.py \
        packages/spark_ds41/spark_ds41/tilelang/glp.py

Runs:

- py_compile on both changed source files and both changed test
  files: OK.
- Reader and module verification against the patched module with a
  local harness (synthetic GGUF files in the repo tests' own layout;
  the full model suite needs the recipe environment and runs in CI):
  clamp plus tau read back exactly; tau defaults to 0 under clamp; an
  unclamped file reads clamp None; a clamp value other than relu is
  refused; glp.clamp_tau without glp.clamp is refused; a non finite
  tau is refused; GLPSteering carries the clamp flag and the tau
  buffer. 7 of 7 checks passed.
- New tests in packages/spark_ds41/tests/models/test_deepseek_v4_1_glp.py
  (7 reader and module tests) and
  packages/spark_ds41/tests/kernels/test_deepseek_v41_tilelang_glp.py
  (clamped fp64 reference tests for the stream fold, the mean fold and
  the attention write) are included for the GPU suites.

Not in this change: the spec v4 runtime gate (probe before steer) and
the LEACE oblique projection. Both are separate reader features and
belong in their own pull requests.

Fix round (same night, after automated review of the first head):

- declare() in tilelang/glp.py now takes clamp and forwards it in both
  branches; the first head passed clamp from declare_kernels into a
  declare() whose signature had not been updated.
- glp_steer_write_kernel takes clamp before threads; the first head
  passed it positionally into the threads slot via _write_kernel.
- The boot log line quotes the info clamp_tau key; the first head had
  the key unquoted and would have raised NameError on a clamped file.
- The model test fixture records calls in a list subclass; a plain
  list rejects attribute assignment.
- glp.clamp_tau validation also rejects magnitudes past the float32
  maximum: a GGUF float64 metadata value of 1e300 passes isfinite and
  would have become inf in the float32 tau buffer.

Re-verification: the local harness grew to 11 checks, adding the full
glp_steering path with a clamped file (exercises the boot log line),
declare_kernels forwarding on both hook points, and the float64 tau
overflow refusal. 11 of 11 passed.

Fix round 2: the kernel declaration test expectations now include the
explicit mean-stream and clamp positional arguments that declare()
forwards (plain, mean-stream, and write declarations).

Fix round 3 (independent review of the second head, against the spec
text in msuiche/weightless docs/spec/GLP.md):

- A negative glp.clamp_tau is now refused: the spec states a negative
  tau must fail closed, since it would steer the negative half-space
  the clamp exists to leave alone.
- glp.spec_version 4 is accepted when the only v4 feature present is
  the clamp: the spec assigns version 4 to files carrying glp.clamp,
  so a conformant file could never load before. Version 4 files
  carrying glp.stream_convention, glp.layer_biases, or probe.* keys
  are refused, since this reader does not implement those features.
  A glp.clamp key below version 4 is refused (checklist item 11).
- glp.clamp = "none" is accepted as the spec value it is (the
  symmetric default) and reads as unclamped.
- A boolean glp.clamp_tau is refused; the check is now a strict type
  test, matching how the reader treats spec_version and rank.
- The clamped reader tests now write spec_version 4 files, and new
  tests cover each refusal above plus a version 4 fold file.

Local harness coverage is now 15 checks, all passing.

Fix round 4 (follow-up automated review of the third head, both
findings verified against the spec checklist before fixing):

- glp.orientation_margin is now verified when present (item 13):
  every recorded margin must be strictly positive, malformed entries
  refuse, and a relu file without the key loads with a warning that
  row orientation is unattested.
- An orphan glp.probe_sha256 is refused (item 14): the digest key is
  a glp.* key, so the probe.* prefix refusal did not catch it.

Local harness coverage is now 18 checks, all passing.

Fix round 5 (follow-up review of the fourth head): the orientation
margin parser now validates the whole entry, exactly one separator
and an integer or rank dotted layer identifier, so misshapen entries
(garbage:0.1, 1:2:0.1, a bare 0.1) refuse instead of passing on the
margin alone. Rank form entries (3.1:0.31) are accepted. Local
harness coverage is now 20 checks, all passing.

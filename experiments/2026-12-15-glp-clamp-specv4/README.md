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

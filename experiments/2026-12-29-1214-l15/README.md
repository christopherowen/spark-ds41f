# Flash 1214 short assistant continuations on TP4

I came across [this Bilibili video at 12:40–13:20](https://www.bilibili.com/video/BV1Gz2WzoEUU/?t=760).
The [implementation at 12:50](https://www.bilibili.com/video/BV1Gz2WzoEUU/?t=770)
led me to [karminski's reproduction and report](https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov/blob/6c1ec2b8ad190ef513c34689eb6b303e0fbb71b2/results/final_report_zh.md).
Credit for the diagnosis, contrasts, long system prompt and basis goes to
karminski (see LICENSE.karminski). This experiment tests whether the same
intervention works with C90's deferred mHC fold and optional Weightless steering.

## Hypothesis and boundary

We tested whether joint L15 projection prevents leading newlines at
temperature zero on both routes. The paired prefixes in cases.json include
a capitalization change and a change of the preceding user turn. Free greeting
generation is a separate check because it can avoid the vulnerable boundary.

The sole model intervention is a rank-two projection after the full
zero-based layer 15 FFN post, before layer 16 pre-mix, normalization or Engram.
For each token, flatten all four streams in stream-major order, compute
`h - (h @ B.T) @ B` in FP32 with B shaped [2, 20480], then return to BF16.
The GLP v4 concat kernel sees a complete row on each participating rank.
SP partitions rows. Existing FFN partials must finish before projection.

The experimental patch keeps the ordinary Weightless row mask intact.
On a Weightless row its existing fold runs first, leaving identity comb
and zero post, so the next fold preserves the projected residual. On an
unmarked row the L15 kernel performs the original fold. An independent
all-ones buffer covers BOS, prefill and target verification/decode in both
graph variants, including padding rows. The patch disables the L15 direct
FFN path and prevents the SP AB bypass. Graph replay, extra memory traffic
and redundant folding of marked rows deserve profiling.

## Reproduction

This directory is an experiment only. Checking it out changes no defaults.
Use a disposable checkout of the matching source and a separate cache per
arm (including prefix, persistent NVMe, SavedSlots and JIT). Keep the same
1214 weights, matching C90 image, TP4 ring, speculative settings and dual
model setup. See base.json for identity. The site used a local operations
commit on top of candidate-90. The original model.py matches the review base.

From the repository root with Python, PyTorch and NumPy installed:

```sh
D=experiments/2026-12-29-1214-l15
T=$(mktemp -d)
curl -fLsS https://raw.githubusercontent.com/karminski/deepseek-v4.1-flash-1214-issue-pov/6c1ec2b8ad190ef513c34689eb6b303e0fbb71b2/results/fix/subspace_L15_1214.pt -o "$T/basis.pt"
python3 "$D/convert.py" "$T/basis.pt" "$T/basis.gguf"
git apply --check "$D/l15.patch"
git apply "$D/l15.patch"
```

The converter pins both hashes and validates orthogonality before writing.
No weights or GGUF are included. For the treatment only, mount the generated
basis read-only at `/opt/site-l15/basis.gguf` and the patched
`packages/spark_ds41/spark_ds41/model/model.py` over the installed
`spark_ds41/model/model.py` on every rank. Keep the existing Weightless
vector and alpha 1.25. The patch deliberately fails with a missing or wrong
basis. Verify both the existing GLP line and `Site L15 ON` on all ranks.
Use unmodified model.py for the baseline.

Set API to the backend URL ending in /v1, BASE and WL to its two served
names. For the optional gateway set GW to its /v1 URL and A and B to its
corresponding aliases. Use trusted local endpoints. Run before and after,
then recreate the treatment containers and repeat with a fresh output name.

```sh
python3 "$D/replay.py" --api "$API" --models "$BASE" "$WL" --out "$T/prefix.jsonl"
python3 "$D/replay.py" --api "$API" --models "$BASE" "$WL" --suite single --out "$T/single.jsonl"
python3 "$D/replay.py" --api "$API" --models "$BASE" "$WL" --suite full --gateway "$GW" "$A" "$B" --out "$T/full.jsonl"
```

The standard-library client consolidates the original site scripts. The
full suite includes a four-request mixed batch and a synthetic retrieval
prompt generated in memory. It stores responses locally. Inspect errors,
newline flags and the exact first token separately. The strict ok field
also checks expected wording, model identity and structured outputs, so a
different grammatical continuation can fail that check. Tool calls are
parsed without executing them. The code case checks one expression.

## Offline evidence and scoring

[results.json](results.json) summarizes [the receipts](runs/) by run and
route. Each line retains the case ID, route, delivery path and selected native
response fields. These are redacted extracts of synthetic tests. Full envelopes
stay local. Model names are mapped consistently to route labels. We omit host
details, timestamps, IDs, timing, reasoning and most logprobs. For control4 we
retain the first emitted token and two reported alternatives when available.
Request fixtures are in cases.json. The extra run also includes an earlier
shorter retrieval probe (long, expected LEMON-5182) and one-token continuations
(single- prefix).

| Run | What changed | Observation |
| --- | --- | --- |
| stock | Initial base service | Natural Hi was fine. All five fixed targets started with a newline. |
| iso_stock, l15 | Isolated base and L15-only routes | All 17 direct base texts matched stock. The L15 route cleared the five target newlines. |
| extra | Same isolated service | One-token, mixed, retrieval and smoke checks. The base route retained the failure in mixed batches. |
| restored | Both original routes, without L15 | Direct target newlines on 5/5 base and 4/5 Weightless. |
| first, reboot | Joint L15 after optional Weightless, then fresh containers | 54/54 on each boot, including 4/4 tool probes per boot. Both routes had 0/5 target newlines on each boot. |

The initial isolated launch omitted environment values and failed validation
before model load. It produced no inference responses. The retry used the
resolved recipe. The control4 base continuation with an eight-token limit
started with `" help"` even though `" I"` had higher reported log probability.
The single-token base probe produced `" I"`. The cause remains open.
The strict continuation check counts this wording mismatch as a failure.
The newline metric counts only direct target prefixes.

The original tool check inspected only the first call. We rescored the same
responses offline, requiring finish_reason `tool_calls` and exactly one
function call named `lookup` with JSON arguments containing only
`{"order":"A731"}`. All eight tool responses across the two full runs passed,
one per route and path per boot. The earlier isolated tool probes are counted
separately. No tools were executed. These are repeated checks of the same
fixtures, not independent trials.

Run from this directory with Python 3.9 or newer:

```sh
python3 -m unittest test_replay
python3 summarize.py | diff -u results.json -
```

This is a correctness probe on selected examples. It cannot establish
population incidence, unchanged general quality or a speed benefit.

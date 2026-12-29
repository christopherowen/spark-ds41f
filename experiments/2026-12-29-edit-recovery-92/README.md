# Resuming a copy after an edit

Base `2ca30ce13f1cea5cadd584fae5d1dfd21cbea341`. The [profile](tp1.json) keeps the candidate-92 r2
image, TP1 layout and native readers. Both arms load the Python package
read-only from their detached Git checkout on dgx2. The control package
is identical to `7cb4bc77cc066cc72ee216ddfced18d67bc8d3df`.

## Proposed comparison

Measure the interaction of the three related copy rules from `236b89407eb`.
The drafter can override a predicted copy around a change, retain word
replacements and resume from a cursor. Leave the verification budget and
the model unchanged. Compare the time to finish edits, including the
first token, and the decode rate for code and prose. Check direct copies
and the short answers that follow for regressions.

Require two starts per arm, equal output hashes and lengths, no serving
errors and at least 2.6 GiB available. Keep a change only if edits improve
beyond both boot spreads, with no repeatable losses in other groups. Any
gain in this screen still needs a broader performance and quality check.

## Workload

[The collector](screen.py) uses the pinned Sonar matrix client. Start with
two warmups, then one prose and one code request, both copy prompts, both
edits, and another prose and code pair. Give every request a fresh cache
salt. Use greedy sampling, thinking off and three seconds between requests.
Short outputs run to 256 tokens. Copies and edits use natural endings up
to 1,600 tokens. Keep the prompts file with SHA-256
`db9431191f3907a9c6359e4c96c9781c69d8d49c9522dc813ec8d94541e17d72`
on the host.

Before each operation check scheduling, the published revision, image
identity and the empty private ring. Start with the normal fan curve
active and the hottest zone below 55 °C. Only apply a reviewed plan in
an authorized window. Use an empty results directory per boot.

```bash
p=experiments/2026-12-29-edit-recovery-92
a="$HOME/spark-lab/agents/edit-recovery-92/runs/$arm"
mkdir -p "$a" cache/smoke-kv
bin/spark --cluster-config "$p/tp1.json" doctor
bin/spark --cluster-config "$p/tp1.json" cluster start --unqualified-shape
bin/spark --cluster-config "$p/tp1.json" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$p/tp1.json" doctor --live
python3 -B "$p/screen.py" ../prompts.json "$a/client.json"
docker logs --timestamps spark-ds41f-edit-recovery-92 > "$a/engine.txt" 2>&1
bin/spark --cluster-config "$p/tp1.json" cluster stop --remove
bin/spark --cluster-config "$p/tp1.json" cluster stop --remove --apply
```

## Result on 29 December 2026

**Keep this as an experiment.** Both edit gains exceeded the repeat spread.
The no-loss condition on unrelated answers remains open. See the [four boots
and intervals](measurements.md), [test commands](validation.md) and
[per-request records](results/runs.json).

| Request | Control tok/s | Resumption tok/s | Rate change | Time to finish, control → resumption |
|---|---:|---:|---:|---:|
| Edit code | 36.57 | 39.47 | +7.94% | 29.58 → 27.76 s |
| Edit prose | 35.74 | 40.38 | +12.98% | 27.47 → 25.03 s |
| Copy code | 48.23 | 48.13 | −0.21% | 24.33 → 24.37 s |
| Copy prose | 40.01 | 39.91 | −0.26% | 25.03 → 25.09 s |
| Unrelated code after edits | 25.41 | 25.19 | −0.87% | 11.21 → 11.30 s |

The two edits together saved 4.26 s per run. Both treatment starts trailed
both controls on the final code request. The difference is small and the
interval spans zero. Prose before the copies also lost 0.43% in rate.
The earlier timing on the first token of the unrelated prose answer
helped by 4.21%. This small sample cannot rule out a cost to ordinary
answers. Separate cursor, word and disagreement handling next. Measure
time in the no-copy path and run more code requests before and after each
edit, including insertion, deletion and slot reuse.

The 172 focused tests passed. All forty responses matched the control's
hashes, input and output lengths and stop reasons. No engine error patterns,
memory guard events or new drive thermal or media error counts. Available
memory stayed at or above 3.27 GiB on launch and 3.79 GiB while serving.
The live check advised defragmenting weights on all four boots. Files
were left in place. A preliminary setup used the wrong scratch path and
stopped before launch. The detached checkout and profile were aligned
before the first start.

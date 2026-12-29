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

# Prompt reads on one Spark

Base `2ca30ce13f1cea5cadd584fae5d1dfd21cbea341` (candidate-92 r2, built at `7cb4bc77cc066cc72ee216ddfced18d67bc8d3df`). The
control uses the published package from that build. The [profile](tp1.json)
points at an isolated checkout, container and NVMe KV ring on dgx4. Every
arm uses the same read-only package mount and the prebuilt r2 native readers.
The [screen](screen.py) uses the pinned Sonar matrix collector. Results
here compare arms of this experiment only.

## Question and decision before timing

Does changing the cap on next-layer expert reads during attention improve
time to first token at 120K without hurting the answer that follows?
The current cap is 128. Keep the 8,192-row policy and the probability
filter fixed. In a separate experiment they can be varied independently.
No changes to weights, sampling, cache capacity, scheduling or arithmetic.

The control is `21bf9ef61843f7eef85e73ea2172e3b457588412`. The first trial raises the
cap to 192 only while an encoder plan is active and the local layer
has at least 32,768 rows. Keep 128 on the last, short or unplanned
chunk. The probability filter still applies to every later chunk.
Check the 32,767/32,768 boundary, protected slots, output bits through
several waves and the first decode after the pool returns.

Use two independent starts of each arm on the same host. Count both 120K
prompts in order and compare the per-boot means. A win must beat both
control boots and both repeat margins. Check both texts separately.
Reject incorrect responses, changed text or lengths, guard trips,
memory below 2.6 GiB and engine errors. Keep the 8K and 32K timings,
decode after both long prompts and the next short requests. A repeatable
loss outside the control spread blocks adoption. The drive counter
samples all reads on the device at 100 ms intervals. It cannot count
expert misses or distinguish useful and abandoned reads.

## Workload

The input file's SHA-256 is `db9431191f3907a9c6359e4c96c9781c69d8d49c9522dc813ec8d94541e17d72`.
Use the recorded inputs on the host. Run the first two warmups, the first
8K document, all three 32K and both 120K documents, then the first
single prose and code questions. Each request gets an independent cache
salt, thinking off, greedy output, ignored EOS and a three-second pause
before dispatch. Keep 128 output tokens per document and 256 elsewhere.
Check every embedded code word and hash the full text.

Before each operation check scheduling, the published revision, image
identity and the empty private ring. Start with the normal fan curve
active and the hottest zone below 55 °C. Only apply a reviewed plan in
an authorized window. Use an empty results directory per boot.

```bash
p=experiments/2026-12-29-prompt-read-92
a="$HOME/spark-lab/agents/prompt-read-92/runs/$arm"
mkdir -p "$a" cache/smoke-kv
bin/spark --cluster-config "$p/tp1.json" doctor
bin/spark --cluster-config "$p/tp1.json" cluster start --unqualified-shape
bin/spark --cluster-config "$p/tp1.json" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$p/tp1.json" doctor --live
python3 -B "$p/screen.py" ../prompts.json "$a/client.json"
docker logs --timestamps spark-ds41f-prompt-read-92 > "$a/engine.txt" 2>&1
bin/spark --cluster-config "$p/tp1.json" cluster stop --remove
bin/spark --cluster-config "$p/tp1.json" cluster stop --remove --apply
```

## Result on 29 December 2026

**Retain 128.** The 192 cap missed the primary goal on both starts and
both 120K documents. No reason to widen the cap further on this evidence.
See the [boot results](measurements.md), [test commands](validation.md)
and [request records](results/runs.json).

| 120K | Control | Wider cap | Change ± 95% |
|---|---:|---:|---:|
| Seconds to first token | 33.835 | 34.057 | +0.66% ± 1.01 |
| Whole drive reads to first token, GB | 311.68 | 315.28 | +1.16% ± 0.34 |
| Decode tok/s | 18.44 | 18.54 | +0.53% ± 1.40 |
| Seconds to finish | 40.74 | 40.92 | +0.45% ± 1.20 |

The added 3.60 GB per document is consistent across boots. The latency
interval includes zero. A 0.22 s longer wait on the mean with more bytes
read fails the decision rule. The 8K and 32K waits changed by at most
0.12% on the means. Count distinct encoder keys across chunks and the
bytes actually completed before deciding how much work grouping can save.

The 123 focused tests passed with 23 warnings. All forty responses matched
the control hashes, lengths and stop reasons and all 24 embedded words
were recovered. No engine error patterns or memory guard events. The lowest
observed launch and live headroom were 3.50 and 3.52 GiB. Drive thermal
and media error counters did not increase. The live check recommended
defragmenting weights on each boot. They were left untouched. A preliminary
guard stopped before launch on an old request file. Its owner and date
were checked before the first boot. No partial boot was counted.

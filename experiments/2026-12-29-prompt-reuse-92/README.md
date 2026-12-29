# Expert reuse during long prompts

Use the [prompt-read control](../2026-12-29-prompt-read-92/README.md)
at `21bf9ef61843f7eef85e73ea2172e3b457588412`. The only runtime change
is an opt-in diagnostic. Run the same ten requests on dgx3 twice, on
separate boots, using the r2 image with the observed package mounted read-only.
Use an empty 128 GiB ring each time. This branch is for observation only.
Keep all request text and routing bitmaps on the node. Compare full response
hashes, lengths and embedded words. Record startup, memory and errors.

## Reading the counters

The model reports the resident experts at the start of each large prompt
step. At the next step it reports which experts each encoder layer routed
to, using the existing host counts. Each bit represents a distinct expert
within that layer. Reader counters are cumulative at step boundaries.
The total includes completed background bytes, even partially abandoned
work. The background count is a subset. Pending work may land on the
other side of a boundary. The timer includes the scheduler and tracing.
Only compare adjacent steps of one document.

Count unique keys for the first two encoder-only chunks, all encoder-only
chunks and the final pass separately. A key is the combination of layer
and expert. Subtract the initial resident set to compute a lower bound
for cold reads if each key were fetched at most once. Measure overlap
with the tail before assigning it any savings. Grouping requires enough
memory for activations, slots and scratch, and acceptance on partial
hits, preemption, mixed requests and memory. The bound assumes no
eviction and ignores extra work and lost overlap.

## Commands

Use the same pinned client, holds and thermal checks as the control.
Inspect each plan first and use a separate results directory per start.

```bash
p=experiments/2026-12-29-prompt-reuse-92
a="$HOME/spark-lab/agents/prompt-reuse-92/runs/$arm"
mkdir -p "$a" cache/smoke-kv
bin/spark --cluster-config "$p/tp1.json" doctor
bin/spark --cluster-config "$p/tp1.json" cluster start --unqualified-shape
bin/spark --cluster-config "$p/tp1.json" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$p/tp1.json" doctor --live
python3 -B experiments/2026-12-29-prompt-read-92/screen.py ../prompts.json "$a/client.json"
docker logs --timestamps spark-ds41f-prompt-reuse-92 > "$a/engine.txt" 2>&1
bin/spark --cluster-config "$p/tp1.json" cluster stop --remove
bin/spark --cluster-config "$p/tp1.json" cluster stop --remove --apply
```

## Result on 29 December 2026

**Group reuse is worth a prototype.** A wider queue by itself cannot make
7,538 to 7,559 distinct keys fit into 5,060 usable slots. In both traces
the three encoder-only passes ran exactly 32,768 rows each. The tail
ran 21,679 rows. Of 5,927 slots, 563 were unmapped. Another 304 were
lent to scratch by the second pass. This leaves 5,060 before other
restrictions such as protected slots.

| Boot, document | First three passes GB | Distinct across them | Absent at start | Best possible GB saved for two / three passes | Tail GB |
|---|---:|---:|---:|---:|---:|
| 1, first | 188.43 | 7,559 | 4,911 | 50.44 / 100.79 | 103.00 |
| 1, second | 184.67 | 7,538 | 4,772 | 49.83 / 99.51 | 98.79 |
| 2, first | 188.45 | 7,559 | 4,911 | 50.48 / 100.81 | 102.78 |
| 2, second | 184.66 | 7,538 | 4,771 | 49.83 / 99.51 | 98.39 |

Each slot has a stride of 17,846,272 bytes. The savings ceiling includes
any redundant completed traffic in the same interval. A group can still
evict useful experts and pay for them in the tail. The tail reused 7,326
or 7,194 of the distinct keys. Across the first three passes the recorded
W13 and W2 wait counters together amount to 4.79–5.13 s. Reading fewer
bytes during overlapped work will not save that time again. Compare the
tail and the whole response after any grouping change.

[Every step group](results/steps.json) records the first interval and
the decode steps up to the last sampled boundary. Check the [first
eight steps](results/restore.json) separately. All twelve documents
moved from 5,364 to 5,927 mapped slots at the boundary between steps
three and four. Subtracting the reader wait counters leaves 338–367 ms
there, versus 78–86 ms on average on the other seven steps per document.
Time the operations in `_take_memory_back` directly before changing policy.

Both boots used `875b20024b329f5ac7e2e4f27b0996dbe82a94d5`. All 20 responses
matched in text hash, input and output lengths and stop reasons. All
12 code words were recovered. There were no engine error matches,
health warnings or guard events. Launch and live minima were 3.28 and
3.80 GiB respectively. [Boot checks](measurements.md) and [the reduced
records](results/runs.json) preserve both trials. To extract the layer
summaries from the original logs, run the following in the same checkout.

```bash
python3 -B experiments/2026-12-29-prompt-reuse-92/summarize.py ../runs/trace-{1,2}/engine.txt
```

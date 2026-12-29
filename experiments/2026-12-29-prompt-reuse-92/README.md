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

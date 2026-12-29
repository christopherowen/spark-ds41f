# Code after edits

Repeat the [edit workload](../2026-12-29-edit-recovery-92/README.md) on dgx2.
Compare steps, verification widths, resident sets, hits, misses and
native reader bytes before and after the two changed requests. Check the
nonzero count in each slot's copy state immediately after reset. Sampling
forces a synchronization at the request boundary. Only the edit rules differ.

The base combines `875b20024b329f5ac7e2e4f27b0996dbe82a94d5` and
`41eecc80909c5fec9b19666b1e2bfd900faf7c46`. The observer is identical
in both arms. Durations include logging. Use the original trials for
timings. Use separate clean boots for this accounting, two per arm.
Keep route sets on the node. Save aggregate counters and compare
every answer and length. Run on a clean detached revision after checking
the exclusive window and each plan, with an empty private ring.

```bash
p=experiments/2026-12-29-edit-attribution-92
a="$HOME/spark-lab/agents/edit-attribution-92/runs/$arm"
mkdir -p "$a" cache/smoke-kv
bin/spark --cluster-config "$p/tp1.json" doctor
bin/spark --cluster-config "$p/tp1.json" cluster start --unqualified-shape
bin/spark --cluster-config "$p/tp1.json" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$p/tp1.json" doctor --live
python3 -B experiments/2026-12-29-edit-recovery-92/screen.py ../prompts.json "$a/client.json"
docker logs --timestamps spark-ds41f-edit-attribution-92 > "$a/engine.txt" 2>&1
bin/spark --cluster-config "$p/tp1.json" cluster stop --remove
bin/spark --cluster-config "$p/tp1.json" cluster stop --remove --apply
```

# Where encoder reads go

Instrument the two prompt read policies from the [original experiment](../2026-12-29-prompt-read-92/README.md).
Use the same ordered ten-request collector on dgx4. Compare the allocated
and discarded reads against the exact route bitmaps at each encoder layer.
Distinguish cold reads, evictions, requests with no consumer, cancellation,
and the next chunk's first layer. Check accounting against completed
native reader bytes. The cap is the only policy difference.

The base combines `875b20024b329f5ac7e2e4f27b0996dbe82a94d5` and
`41eecc80909c5fec9b19666b1e2bfd900faf7c46`. The observer is identical
in both arms. Durations include logging. Use the original trials for
timings. Use separate clean boots for this accounting, two per arm.
Keep route sets on the node. Save aggregate counters and compare
every answer and length. Run on a clean detached revision after checking
the exclusive window and each plan, with an empty private ring.

```bash
p=experiments/2026-12-29-read-attribution-92
a="$HOME/spark-lab/agents/read-attribution-92/runs/$arm"
mkdir -p "$a" cache/smoke-kv
bin/spark --cluster-config "$p/tp1.json" doctor
bin/spark --cluster-config "$p/tp1.json" cluster start --unqualified-shape
bin/spark --cluster-config "$p/tp1.json" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$p/tp1.json" doctor --live
python3 -B experiments/2026-12-29-prompt-read-92/screen.py ../prompts.json "$a/client.json"
docker logs --timestamps spark-ds41f-read-attribution-92 > "$a/engine.txt" 2>&1
bin/spark --cluster-config "$p/tp1.json" cluster stop --remove
bin/spark --cluster-config "$p/tp1.json" cluster stop --remove --apply
```

# Time to return memory to experts

Base `875b20024b329f5ac7e2e4f27b0996dbe82a94d5`. The [reuse trace](../2026-12-29-prompt-reuse-92/README.md)
showed a pause when 563 slots came back before decode step four.
Measure the wall time of each existing operation on two more fresh
starts of the same ten requests on dgx3. No new CUDA synchronization,
allocation policy or change to the memory guard. Only the timer is new.
Keep the same prompt hashes and stop conditions. Record the durations
of synchronization, returning workspaces, clearing the allocator cache,
fitting memory, unmapping, mapping and opening the slots. Check that the
sum of the parts explains the elapsed interval before assigning a cost.

## Commands

Use the same pinned client, holds and thermal checks as the control.
Inspect each plan first and use a separate results directory per start.

```bash
p=experiments/2026-12-29-restore-cost-92
a="$HOME/spark-lab/agents/restore-cost-92/runs/$arm"
mkdir -p "$a" cache/smoke-kv
bin/spark --cluster-config "$p/tp1.json" doctor
bin/spark --cluster-config "$p/tp1.json" cluster start --unqualified-shape
bin/spark --cluster-config "$p/tp1.json" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$p/tp1.json" doctor --live
python3 -B experiments/2026-12-29-prompt-read-92/screen.py ../prompts.json "$a/client.json"
docker logs --timestamps spark-ds41f-restore-cost-92 > "$a/engine.txt" 2>&1
bin/spark --cluster-config "$p/tp1.json" cluster stop --remove
bin/spark --cluster-config "$p/tp1.json" cluster stop --remove --apply
```

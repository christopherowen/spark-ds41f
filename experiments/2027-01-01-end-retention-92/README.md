# Does an older saved end change the answer?

Base `a359b2e858f468fbbebcd8d1987346ace3350169`, candidate 92 revision 8.
Compare with PR #1553 at `2d2b4642f3ceefc762da20c21dc112f20376d518` applied to that base.
Both runs use the same Flash-1214 snapshot, four-node ring on 64 KiB pages,
revision 7 image with the source package mounted read-only and the same
local weight packs. The experiment changes the retention count and the
associated early rejection together. Measure lookup cost separately.

The replay policy in revision 8 changed since the PR's original measurement.
Cover eight lengths of natural input from `docs/methodology.md`, with four
families of requests. Replay a genuine continuation, change a prompt three
tokens before its end, ask a different question earlier than that and repeat
an identical prompt. Keep histories separate with cache salts. Use 288
unrelated requests to exceed the old table capacity, with room in the new
table. Check the prompt and donor identities, token IDs, reported chosen-token
log probabilities, replayed token counts and first-token latency. Use separate
two-token timing requests without scores. Record memory, energy and errors.
Preserve all runs including failures. A genuine continuation can use the
preceding answer's decoder history. A changed question must not silently
become a continuation through retention alone.

Use control, change, change, control order. Independent starts use a fresh
engine, a retained JIT after the first launch, and distinct request salts.
Do not infer a startup improvement. Use the same pinned Sonar client
and verify all ranks' revision and image on each run. Stop the group on
failure and exclude any unverified launch.

```bash
exp=experiments/2027-01-01-end-retention-92
profile=$exp/ring.json
bin/spark --cluster-config "$profile" doctor
bin/spark --cluster-config "$profile" cluster sync
bin/spark --cluster-config "$profile" cluster sync --apply
bin/spark --cluster-config "$profile" cluster start --unqualified-shape
bin/spark --cluster-config "$profile" cache status
bin/spark --cluster-config "$profile" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$profile" doctor --live
python3 -B scripts/sonar_determinism.py http://127.0.0.1:8000 --tokens 32 --long-lines 100
python3 -B "$exp/age.py" "$capture"
bin/spark --cluster-config "$profile" cluster stop --remove
bin/spark --cluster-config "$profile" cluster stop --remove --apply
```

Check each plan before applying and skip sync if already at the target.

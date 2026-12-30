# Short requests on candidate 92 TP1

This [optional profile](tp1.json) extends [the ordinary 64 KiB TP1 profile](../2026-12-29-candidate-92/tp1.json). It uses the installed r7 image. The only change is the output and compressor prefetch budget at five and six rows. Keep 12 MB at 17–32 rows and the existing defaults everywhere else. No kernel changes are included. The ordinary candidate, smoke and 4 KiB profiles are unchanged.

Base `b8c6f9b632a63571a081718a1cbf1a2b2ae33ea0`. The [installed check](installed.json) used `710dc614a423cfd4524c51a721ed5f468976e3b0`. The overlay at `ab7d0b3acfad0e1206144be67cc904b069b42cab` resolves to the same runtime configuration, including all 86 serving arguments. The ordinary profile still uses `17-32=12`. All 14 smoke answers and lengths matched the two stored controls, including the 138,574-token prompt. Default and profile doctor checks, package identity and build checks passed.

## Where it helped

In the short screen each clean boot ran six initial requests followed by eight alternating prose and code pairs. One request at a time, 256 output tokens, no thinking and temperature zero. The [six new pairs](pairs.json) used the same prompts in both arms. Every answer and draft count matched. Pair order reversed within each machine.

| Measurement | Mean rate change | 95% interval over six pairs |
|---|---:|---:|
| Prose after first text | +0.152% | −0.077% to +0.381% |
| Code after first text | +0.177% | +0.061% to +0.292% |
| Total for all 22 | +0.135% | +0.0004% to +0.270% |

Code improved in all six pairs. With only three machines the interval across machine means includes zero for both code and prose. The wider [79-request check](full.json) averaged 987.307 s versus 986.503 s with the usual budget. The difference is within uncertainty. The main cost was in the eight-stream groups, with variation in the number of decode calls and bytes read. Both trials returned the same 79 answers and passed all 12 retrieval checks. This is a narrow experiment for short requests, with no demonstrated improvement across the full workload.

## Reproduce

The timing source used the same TP1 package tree for both arms. It differs from the installed package only in the sharded draft projection and its test, which a single-rank run does not exercise. See the full evidence at `86506fd9907671ee70e1ddf0f1282b144369db06` on `exp/2026-12-30-attention-92-records`. The experiment directory includes the exact commands, probes, negative results, memory measurements and reductions. These are local Git revisions.

```bash
p=experiments/2026-12-30-tp1-short-requests/tp1.json
bin/spark --cluster-config "$p" doctor
bin/spark --cluster-config "$p" build check
e=86506fd9907671ee70e1ddf0f1282b144369db06
git show "$e:experiments/2026-12-30-attention-92/README.md"
git show "$e:experiments/2026-12-30-attention-92/commands.md"
```

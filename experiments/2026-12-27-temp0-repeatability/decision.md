# Decision

Status: **promote** the cure (`d7b62e9215f`, one small sum in `DFlashSpeculator.capture()`) for every shape with expert
slots on two nodes (recommended; the owner decides). It is not merged and in no candidate.

- On `tp2-switched` candidate 91 r2 gave 19 and 16 wrong answers in 476 on two boots, and 6 in `check.py`. With the cure it
  gave none on two boots, and none in `check.py`.
- It gains speed: 0.6 to 16% on the benchmark's questions, 3% less time for a mixed load (`README.md`, Speed).
- It is the only path; the code has no switch. Shapes with one node skip it. Larger shapes run one 128-byte sum at start.

Release 1221 has the fault as well (14 wrong answers in 476 on one boot, and the zeros seen on node 0). `main` and
candidates 87 to 91 have the same code.

Pull request 1506 does not cure it: 19 and 18 wrong answers on two boots, 13 in `check.py`. Serving never reached the case it
closes in the traced steps. Its change did no harm here and cost no speed, so whether to take it as hardening is the
owner's choice. Nothing of it is taken over on this branch.

`tp1` does not have the fault: 0 varying answers on nine boots, and 0 wrong in `check.py`. The report that candidate 90 is not repeatable there came from the benchmark's hash.

Open:

- `tp2-direct` was not run. By reading it has the same fault and the same cure.
- Candidate 91 has moved on to r5 (`037fb985604`). It does not touch the capture path, and this branch merges with it without
  conflicts, but the cure was not run on it.
- Why the fault shows mainly on an engine that has served is not explained.
- The confidence below which a copied token replaces a draft (`SPLICE_CONF_THRESHOLD`, 0.80) acts on two nodes with right
  confidences for the first time. It was not swept again.
- Sonar has to hash one reasoning field before `bin/spark bench` can judge repeatability from candidate 90 on.

# Candidate 92 queue check

The input was `exp/2026-12-29-changes-by-shape` at
`257056d7a06a09bc55488ab0e6046f0216ca80ce`. The original queue stays on
that branch. This check uses the local Git remote-tracking refs for the
existing experimental and fix branches.

Against r1 the original list had 18 entries already included, nine entries
whose original ring branch conflicts in `tilelang/mhc.py`, and one
`hold-last-step` conflict in `expert_slots/cache.py`. The two planned-round
warnings were also about the ring conflict with read-ahead and L2.

| Rows in the pinned queue | Disposition for candidate 92 |
| --- | --- |
| 1, 11, 17–19, 21–33 | Included. The 17 heads account for 18 rows because attention read-ahead includes the L2 change. |
| 2–8, 14–15 | Next. Use the existing joint head `4ced920dabe` instead of replaying the old ring head. Its merge tree is clean. It still needs an engine screen on one node and then the ring. |
| 9 | Parked. Join `cache.py` with the prompt and reader changes before testing eviction of the previous step. Trace hits alone cannot establish throughput. |
| 10 | Parked. [Four-stream prose](../../2026-12-29-two-spark-memory-to-slots/results/compare.txt) took 0.816–0.817 s to first token with pairs and 0.712–0.713 s on the base. First validate pair counts, then isolate eviction on the larger pool. |
| 12, 13, 16, 20 | Next. Time pair counts, prefetch pacing and the copy rules separately. Compare the joined build with recorded runs. |

With these dispositions the checker exited 0 on both r1 and r2
(`7cb4bc77cc0`) with 62 included, 13 next, 71 parked and 36 dropped.
The inclusion column records the first revision containing the changes.
This is a consistency check. It conveys no
engine results for the queued work.

To reproduce from this checkout, extract the queue into a scratch
directory. This changes only the checker’s target and displayed build
number plus the row dispositions above. The original planned refs,
commit lists and fault checks stay intact. A later set of remote-tracking
refs may have new work.

```sh
q=experiments/2026-12-29-changes-by-shape
t=$(mktemp -d)
git archive 257056d7a06 "$q" | tar -xf - -C "$t"
python3 -B - "$t/$q" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
check = root / "check_queue.py"
text = check.read_text().replace('CANDIDATE = "origin/exp/2026-12-27-candidate-91"', 'CANDIDATE = "HEAD"')
text = text.replace(r"candidate-91 \(?r", r"candidate-92 \(?r")
check.write_text(text.replace("Counted against candidate-91 r", "Counted against candidate-92 r"))
queue = root / "queue.md"
out = []
for line in queue.read_text().splitlines():
    row = [s.strip() for s in line.strip("|").split(" | ")]
    if len(row) == 9 and row[0].isdigit() and row[2] == "next":
        i = int(row[0])
        if i in (1, 11, 17, 18, 19) or 21 <= i <= 33:
            row[2], row[8] = "in the candidate", "candidate-92 r1"
        elif 2 <= i <= 8 or i in (14, 15):
            row[3] = row[3].replace("2026-12-29-kernels-for-the-ring",
                                    "2026-12-29-kernels-with-read-ahead", 1)
        elif i in (9, 10):
            row[2] = "parked"
            why = ("Merge cache.py with read-ahead before four boots." if i == 9
                   else "Four-stream prose TTFT rose 14.6%. Retest with 10,900 slots.")
            row[6] = "Stays parked: " + why + " " + row[6]
        line = "| " + " | ".join(row) + " |"
    out.append(line)
queue.write_text("\n".join(out) + "\n")
PY
python3 -B "$t/$q/check_queue.py" --no-fetch --write
git merge-tree --write-tree --name-only --no-messages HEAD 4ced920dabe
```

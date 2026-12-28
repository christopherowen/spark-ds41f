# Decision

Status: **retain for more evidence**

Keep the change on this branch, without a switch. It is not promoted and not in a build.

- It saves what it was meant to: no row from the end token on is live any more, and answers end sooner
  on `tp1` and `tp2-switched` with the same tokens (`runs/list-tp1.txt`, `runs/list-tp2.txt`,
  `runs/trace-1-against-2.txt`).
- Arm 3 was chosen by a rule written before the last boot was read. Its margin over arm 1 is thin
  (`runs/arm3-against-arm1.txt`).
- Rejected: arm 2, no live row in the step after the end. It ends single answers soonest and starts the
  next turn 0.095 ± 0.063 s later on `tp1`. It is not in the code.

Before it goes into a build:

1. Measure `tp4` (and `tp3`): not done, and steps without a draft cutoff take another kernel there too.
2. The saved-end gate fails on `tp2` before the change (2 and 9 wrong answers) and after it (10, 10 and
   6). The fault is older; that the change makes it more frequent is not excluded.

Observed regressions: none in time. About half of the follow-up turns find 2 tokens less in the cache.

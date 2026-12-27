# Decision

Status: **reject**

Do not build a copy drafter that learns edits.

- On held-out agent transcripts it saves 0.55% of the steps and 0.28% of the time ([held-out](runs/held-out.txt)), and 0.24% of the time comes without learning anything.
- On replies our engine wrote it saves nothing ([recorded](runs/recorded.txt)).
- A gate that knew every outcome would reach 2.2% of the time on agent transcripts. The learner's own work is not counted in any figure.
- Observed losses: short answers take 0.71% longer, and 52 of 600 agent replies are at least 1% slower.
- The large gains are on made-up edits only: 28% of the time on renames and 22% on one field in every record ([edits](runs/edits.txt)).

The simpler rule, resuming a copy at 8 tokens after a full copy, saves 0.31% of the time on agent transcripts and nothing on our own replies. It is not proposed either: if DSpark foresees the edit, as the earlier GB10 test suggests, 0.01% is left.

Look again only if recorded traffic turns out to contain long rewrites that repeat one change many times. The first step then is a replay on DSpark's recorded drafts, not a build.

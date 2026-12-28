# One Spark: the prompt changes of 2026-12-28 side by side

Base: 3110838d417 (candidate-91 r10). Branch: `exp/2026-12-28-prompt-stack`, which holds all five changes. Each arm is the one before it and one change more,
and is compared with that one:

| Arm | Version | What it adds |
|---|---|---|
| `base` | 3110838d417 | |
| `tall` | `exp/2026-12-28-tall-prompt-kernels` | the 96-row prompt kernels, which one and two Sparks had lost |
| `even` | `exp/2026-12-28-even-misses` | a long prompt's missing experts spread evenly over the layers |
| `gaps` | `exp/2026-12-28-prompt-gaps` | less time between a layer's routes and its kernels |
| `drive` | this branch with `drive.json` | 256 slots that the drive writes, with more read ahead (`exp/2026-12-28-copies-during-prompts`) |
| `all` | this branch with `both.json` | chunks of 61,440 tokens while a prompt is alone (`exp/2026-12-28-two-chunks-a-layer`) |

`drive` and `all` cost more code and memory. They are only run if the GPU still waits for experts with the changes before them. At the end the last state kept is compared
with `base`, decode included.

## Rule, written before any run

A change is kept if in both of its boots prompts of some length start sooner than in both boots of the arm it is compared with, and nothing else is worse beyond the spread of
that arm's two boots: other prompt lengths, the tokens after a prompt, decode with one and four requests, a request that arrives during a long prompt, the lowest memory
available. All answers at temperature 0 must be the same. There is no smallest gain.

## Running it

```bash
D=experiments/2026-12-28-prompt-stack
SONAR=... $D/run.sh ~/prompt-stack-runs base-1 tall-1 tall-2 base-2     # then even-1 gaps-1 gaps-2 even-2, and so on
$D/compare.py ~/prompt-stack-runs base-1,base-2 tall-1,tall-2
SONAR=... MARKS=1 $D/arm.sh marks-even origin/exp/2026-12-28-even-misses sizes ~/prompt-stack-runs
```

`unit.sh OUTFILE` runs the unit tests of the checked-out code. `MARKS=1 arm.sh …` counts, for each layer of a chunk, the experts read ahead, how many of them the layer then used, and what it missed besides, and times the CPU between a layer's routes and its kernels.

**Status: nothing run yet.**

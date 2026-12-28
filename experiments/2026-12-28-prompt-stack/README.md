# One Spark: the prompt changes of 2026-12-28 side by side

Base: 3110838d417 (candidate-91 r10). Branch: `exp/2026-12-28-prompt-stack`, which holds all four changes. Each is also on a branch of its own:

| Arm | Branch | What it changes |
|---|---|---|
| `base` | 3110838d417 | |
| `tall` | `exp/2026-12-28-tall-prompt-kernels` | the 96-row prompt kernels, which one and two Sparks had lost |
| `drive` | `exp/2026-12-28-copies-during-prompts` | `tall`, and 256 slots that the drive writes, with more read ahead |
| `chunks` | `exp/2026-12-28-two-chunks-a-layer` | `tall`, and chunks of 61,440 tokens while a prompt is alone |
| `both` | this one at `79abb61e69b` | `drive` and `chunks` together |
| `all` | this one | `both`, and `exp/2026-12-28-prompt-gaps`: less time between a layer's routes and its kernels |

`tall` is compared with `base`. `drive` and `chunks` are compared with `tall`, `both` with each of the two, and `all` with `both`.

## Rule, written before any run

A change is kept if in both of its boots prompts of some length start sooner than in both boots of the arm it is compared with, and nothing else is worse beyond the spread of
that arm's two boots: other prompt lengths, the tokens after a prompt, decode with one and four requests, a request that arrives during a long prompt, the lowest memory
available. All answers at temperature 0 must be the same. There is no smallest gain.

## Running it

```bash
SONAR=... experiments/2026-12-28-prompt-stack/run.sh ~/prompt-stack-runs     # twelve boots: base tall tall base, then the others and back again
experiments/2026-12-28-prompt-stack/compare.py ~/prompt-stack-runs base-1,base-2 tall-1,tall-2
```

`unit.sh OUTFILE` runs the unit tests of the checked-out code. `MARKS=1 arm.sh …` counts, for each layer of a chunk, the experts read ahead, how many of them the layer then used, and what it missed besides, and times the CPU between a layer's routes and its kernels.

**Status: nothing run yet.**

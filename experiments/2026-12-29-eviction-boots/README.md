# Boots of all eviction rules together, on one Spark

**State: prepared, not run.** This branch (`exp/2026-12-29-eviction-boots`) is for tests only; each change has a branch and a record of its own.

- Base of the comparison: `4de50690145`, the arm `held` of `2026-12-28-draft-price-boots`: r14 with the fixed price of a drafted row and the hold of the step before's experts.
- With all rules: `fc7e0735bba`, the same with

| Change | Branch |
| --- | --- |
| a prompt evicts the experts least likely to be read again; pair counts over 8,192 rows; the idle time's reads after an answer | `exp/2026-12-28-prompt-victims` and the ones it builds on |
| the newer half of the slots counts only while steps are narrow | `exp/2026-12-29-window-by-step-width` |
| a prompt step ends the hold; the answers' latest step is held while a prompt runs | `exp/2026-12-29-one-eviction-rule` |
| pair weights averaged by the rows of the requests | `exp/2026-12-29-pair-weights-by-rows` |
| wide steps of answers evict by the answers' rule | `exp/2026-12-29-wide-steps-by-answer-rule` |

They are booted together, because each alone is within the spread of two boots and they meet in the same function. If a group loses, the arm is split.

## Run

On dgx4, directly after the six boots of `2026-12-28-draft-price-boots` and under the same hold. The script waits for their end, and starts nothing if one of their tests or boots failed:

    B=origin/exp/2026-12-29-eviction-boots; git show $B:experiments/2026-12-29-eviction-boots/start-dgx4.sh | ssh dgx4 'cat > ~/one-spark-work/eviction-start.sh'
    ssh dgx4 "nohup bash ~/one-spark-work/eviction-start.sh $(git rev-parse $B) > ~/eviction-turn.txt 2>&1 < /dev/null &"

`turn.sh` runs the unit tests first; if one fails, nothing boots. Then `held-1 whole-1 whole-2 held-2`, about 21 minutes each, 90 minutes in all, over by 07:30 UTC. Elsewhere `turn.sh OUTDIR HOLDER`
does the same on any node with 64 KiB pages, the image `spark-ds41f:exp-candidate-91-r12`, one Spark's Engram rows and this checkout in `~/projects/draft-price`.

The client is the one of the draft price boots, with two groups after it, so that everything before stays comparable: `copy-eight`, and `beside`, a prompt of about 26,000 tokens that comes while two
answers run, twice.

## What the boots should show, set before they run

Decode against `held`, from a replay of both arms (`replays.txt`; its time formula has missed boots by 1 to 3% so far, differences less):

| Group | Expected | |
| --- | ---: | --- |
| `straight-prose`, `straight-code` | 0 | the replay is without the longer pair counts and the prompts' order |
| `four-*`, `after-four-*` | +1.0% | within the spread |
| `eight` | +1.9% | |
| `copy-two` | 0 | |
| `copy-four` | +1.0% | |
| `mix-four` | +4.1% | the one group that has to be clear of the spread |
| `copy-eight` | +0.6% | |
| first token of prompts from 1,400 tokens | 15 to 25% fewer gigabytes read before it | from the record of the prompts' order |
| `beside`: a step of the answers during the prompt | shorter | 116 missing experts instead of 131 at 30,000 tokens |
| `beside`: the 24 steps after it | shorter | 248 instead of 284 |

Rules:

1. All unit tests pass.
2. No group's decode is more than 1.5% below `held`. If one is, the change that acts on it is taken out and booted alone.
3. `mix-four` gains in both boots. If it does not, the weights by rows are not taken over before the cause is known.
4. In `beside` neither the prompt's first token nor the answers' steps get slower.
5. Answers of single requests at temperature 0 are the same, except where `held` differs between its own two boots.

## Cluster shapes

One Spark only. What each change does on two Sparks and what to test there is in its record. Three and four Sparks have no expert slots.

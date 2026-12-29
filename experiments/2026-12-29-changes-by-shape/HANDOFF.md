# Handoff, 29 December 2026: the queue and the ledger

All work stopped at about 08:30 UTC. This folder says what exists, what is in the candidate and what comes next.

## Read first

1. [`queue.md`](queue.md): the plan in six steps, the rules for the nodes, what to do when a candidate comes out, then one row for each change.
2. The handoff of the step that you take:

| Step | Branch `exp/2026-12-29-...` | File under `experiments/` |
|---|---|---|
| a, one Spark's memory; also `dispatch-before-wait` and sixteen requests | `one-spark-memory` | `2026-12-29-slots-leave-room/HANDOFF.md` |
| b, second pair of the read-ahead; also larger chunks beside answers | `prompt-chunks-beside-answers` | `2026-12-29-prompt-chunks-beside-answers/HANDOFF.md` |
| b, closing comparison | `gap-to-the-candidate` | `2026-12-29-gap-to-the-candidate/HANDOFF.md` |
| c, evictions of a prompt and copied text; also reads in a pause and longer copies | `copied-text-by-time` | `2026-12-29-copied-text-by-time/HANDOFF.md` |
| d, pair eviction and pair counts; f, the recording for the hold | `hold-boots` | `2026-12-29-hold-boots/HANDOFF.md` |
| d, two Sparks' memory; also the API server's memory | `two-spark-memory-to-slots` | `2026-12-29-two-spark-memory-to-slots/HANDOFF.md` |
| e, kernels and the prefetch's rate | `kernels-for-the-ring` | `2026-12-29-kernels-for-the-ring/HANDOFF.md` |
| f, the drafts while text is written again | `record-drafts` | `2026-12-29-record-drafts/README.md`, no handoff |
| parked: packed and fresh expert files | `packed-experts` | `2026-12-29-packed-experts/HANDOFF.md` |
| parked: ways that nothing uses | `only-ways-left` | `2026-12-29-only-ways-left/HANDOFF.md` |

[`ledger.md`](ledger.md) has one line for each branch, and the known faults F1 to F17.

## The two checks

    python3 check_queue.py            # in a clone; fetches, prints faults and warnings
    python3 check_queue.py --write    # also renews the counts at the top of queue.md
    python3 check_ledger.py           # branches without a line, and tips that moved

- **`check_queue.py`** fails when a commit under `packages/` or `patches/` is in no row, when a row says "in the candidate" and its commit is not there, when the branch of a next row does not merge or lacks its commits, and when known unsafe code would go in. Lines with "warning" are no faults.
- **It cannot see** whether a figure is right, whether a boot was run, or whether two changes that merge also work together. The closing comparison is for that.
- **For a new commit:** add a line to `queue-commits.tsv` (row, commit, `-` or `older`, title, separated by tabs) and name the commit in its row.
- **For a new order of rounds:** change `PLANNED` in `check_queue.py`.
- `queue.md`, `queue-commits.tsv` and `ledger.md` are edited by hand from now on; the scripts that wrote them are not kept.

## Open and easy to forget

- **candidate-91 r20 (`8a85b519856`) has the memory of one Spark since 08:34 UTC, before its boot beside a screen.** Step a is now that boot, on r20. The branches of the plan stand on r19 and merge r20 first; `pair-eviction-for-candidate-91` conflicts with it in `cache.py`. The other handoffs were written before r20.
- `idle-reads-for-short-questions` must not go in before its new joint form with `cache-back-when-low`, which is in r20, is written. The former one, `b38ffc5f96a`, is given up.
- F16 of the ledger, a kernel's wrong cache mark, is suspected and not checked: `expert_kernels.py steady`, see the handoff of step e.
- Two known losses stay in the candidate on purpose: eight requests with code -1.8%, and two copies at once up to -1.1%. See `draft-price-eight-requests` and `draft-price-two-copies`.

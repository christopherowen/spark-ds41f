"""Factorial screen using the installed manager. CPU reference beyond host admission."""
from collections import Counter
import itertools
from types import SimpleNamespace
import numpy as np
import torch

from spark_dead_probe import ARMS, configure
from spark_ds41.spec_decode.adaptive_verification import AdaptiveVerificationManager

WIDTH = 16


def manager(arm, stale, current, *, device="cpu"):
    class Manager(AdaptiveVerificationManager):
        pass

    configure(Manager, arm)
    m = Manager.__new__(Manager)
    n = len(stale)
    m.req_states = SimpleNamespace(
        req_id_to_index={str(i): i for i in range(n)},
        num_computed_tokens_np=np.ones(n, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.ones(n, dtype=np.int32)),
    )
    m._stale_confidences = [SimpleNamespace(np=stale)]
    m._stale_idx = 0
    m.num_speculative_steps = WIDTH
    m.num_draft_steps = 5
    m.num_bonus_tokens = 1
    m._max_total_logits = 4096
    m.max_cudagraph_tokens = 96
    m.row_cost = 0.049
    m.calibrated_confidence = True
    m.single_req_calibrated_row_cost_scale = 1.55
    m.calibrated_high_row_cost_scale = 0.75
    m.wide_row_cost_knee = 24
    m.calibrated_wide_row_cost_scale = 0.78
    m.dead_rows_tau = 0.2
    m._copy_admitted_drafts_to_host = False
    m._confidence_probs = torch.as_tensor(current, dtype=torch.float32, device=device)
    for key in ("_dead_row_cut", "_batch_draft_capacity", "_num_non_draft_tokens",
                "_cu_num_logits", "query_start_loc"):
        setattr(m, key, torch.empty(n + 1, dtype=torch.int32, device=device))
    return m


def budget(m, widths):
    tokens = {str(i): int(k) + 1 for i, k in enumerate(widths)}
    m.get_num_tokens(tokens, {str(i): [1] * int(k) for i, k in enumerate(widths)})
    return m._batch_budget[2]


def layout(arm, widths, stale, current):
    m = manager(arm, stale, current)
    n = len(widths)
    b = budget(m, widths)
    m._has_admitted_drafts = b > 0
    # CPU analogue of assign_draft_budget: stable descending survival, current
    # confidence, only scheduled positions. Do not rank using stale values.
    prob = np.cumprod(current, axis=1)
    valid = np.arange(WIDTH) < widths[:, None]
    order = np.argsort(-np.where(valid, prob, -1).flatten(), kind="stable")
    admitted = np.bincount(order[:b] // WIDTH, minlength=n)
    dead = m.dead_row_args(torch.zeros(n+b, dtype=torch.bool), n, padded_rows=n+b)
    assert (dead is not None) == (ARMS[arm][1] and b > 0)
    assert not m._verified_clamped or dead is not None
    assert m._step_dead_rows_tau is None
    live = admitted if dead is None else np.minimum(
        admitted, (prob >= np.exp(dead.log_tau)).sum(axis=1))
    return admitted, live


def rank_check():
    # One repeated aligned 8-gram, six positions mapping to the same home way.
    # Enumerate serial interleavings of the old and new bucket insertions.
    old, new = set(), set()
    positions = [i for i in range(1, 200) if (i ^ (i >> 4)) % 4 == 0][:6]
    for order in itertools.permutations(positions):
        ways = [0] * 4
        cascade = [0] * 4
        for pos in order:
            if 0 in ways:
                ways[ways.index(0)] = pos
            else:
                ways[0] = max(pos, ways[0])
            carry = pos
            for i, prev in enumerate(cascade):
                cascade[i], carry = max(prev, carry), min(prev, carry)
        old.add(tuple(sorted(ways)))
        new.add(tuple(cascade))
    assert len(old) > 1 and new == {tuple(positions[::-1][:4])}
    print("720 insert orders, distinct retained sets", len(old), len(new))


def distribution(live, trials=32768):
    # One-hot block verification. A residual excludes the rejected draft,
    # whereas a bonus is an unrestricted target draw. Compare every reached
    # position against the target, stratified by request and cut.
    rng = np.random.default_rng(4137)
    target = np.array([0.63, 0.24, 0.13])
    worst = 0.
    draws = 0
    for i, k in enumerate(live):
        draft = (np.arange(k) + i) % 3
        p = target[draft]
        joint = np.cumprod(p)
        threshold = joint.copy()
        threshold[:-1] *= (1 - p[1:]) / (1 - joint[1:])
        accepted = np.zeros(trials, dtype=int)
        for j, t in enumerate(threshold):
            accepted[rng.random(trials) <= t] = j+1
        for j in range(k+1):
            reached = int((accepted >= j).sum())
            if not reached:
                break
            probs = target.copy()
            counts = np.zeros(3, dtype=int)
            if j < k:
                counts[draft[j]] = (accepted > j).sum()
                probs[draft[j]] = 0
                probs /= probs.sum()
            counts += rng.multinomial(int((accepted == j).sum()), probs)
            if reached * target.min() >= 10:
                expected = reached * target
                worst = max(worst, float(np.sum((counts-expected)**2 / expected)))
            draws += reached
    assert worst < 36, worst
    return draws, worst


def main():
    rank_check()
    rng = np.random.default_rng(1209)
    totals = {arm: Counter() for arm in ARMS}
    changed = Counter()
    for n in (8, 4, 2, 1):
        for i in range(128):
            widths = rng.choice([5, 5, 8, 16], n)
            stale = rng.uniform(.25, .99, (n, WIDTH)).astype(np.float32)
            current = rng.uniform(.15, .95, (n, WIDTH)).astype(np.float32)
            if i == 0:
                stale.fill(.95)
                current.fill(.25)
            results = {}
            for arm in ARMS:
                a, v = results[arm] = layout(arm, widths, stale, current)
                assert a.sum() <= 96-n and np.all(v <= a) and np.all(a <= widths)
                totals[arm].update(admitted=int(a.sum()), verified=int(v.sum()),
                                   pruned=int((a-v).sum()))
                if i == 0:
                    draws, worst = distribution(v)
                    print(n, arm, "live", v.tolist(), "committed", draws, "max chi2", round(worst,3))
            for on, off in (("both","host"), ("device","neither")):
                assert np.array_equal(results[on][0], results[off][0])
                assert np.array_equal(results[off][0], results[off][1])
            changed[n] += int(not np.array_equal(results["host"][0], results["neither"][0]))
    assert sum(changed.values()) > 0
    for arm, result in totals.items():
        print(arm, dict(result))
    print("different host budgets per 128 batches", dict(changed))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Can the target tell, half way through, that it will reject a draft?

usage: mid_cut_probe.py CAPTURE_DIR... --checkpoint SNAPSHOT_DIR [--out probe.safetensors]
                        [--rank 63] [--row-ms 2.0] [--step-ms 25.9]

Reads the steps a ``mid_cut.capture`` server recorded and, for every recorded layer, fits
and scores three predictors of "the target emits this draft":

- ``confidence``: the drafter's confidence alone, refitted. What the step already has.
- ``lens``: that plus the LM head read straight off the layer's state. Nothing trained.
- ``probe``: that plus a low-rank map from the layer's state to the final one, and one
  direction for how hard the position looks. This is the file the server loads.

Whole requests are held out for the scores. The drafter is not changed or trained: the
probe reads the target's state and the drafter's finished confidences.

Cutoffs are chosen on the fitting requests and scored on the held-out ones by replaying the
recorded steps: a row dropped after layer L saves its share of ``--row-ms`` (a live row less
a dead one), a draft dropped that would have been accepted loses its token. The recorded
steps had the server's own starting cut, so they are the control.

A better starting cutoff needs no probe, so ``confidence`` gets one first, and the other two
cut only what it leaves. ``over_start`` is what they add. Exit status 1 when no layer's probe
adds MIN_GAIN: stop there.
Runs on the CPU in the serving image, with the engine stopped.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import NamedTuple


class Costs(NamedTuple):
    """Milliseconds a step takes, a row dropped before it saves, and one dropped inside it."""

    step: float
    row: float
    mid: float


LAYERS = 40
MAX_DRAFTS = 7
MIN_GAIN = 0.01  # of tokens a second, held out, over the best starting cutoff
TAUS = (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4)


def survivors(log_odds: list[float], tau: float) -> int:
    """The drafts the server keeps: those before the first whose survival is below tau."""
    survival = 0.0
    for kept, z in enumerate(log_odds):
        survival -= math.log1p(math.exp(-max(min(z, 40.0), -40.0)))
        if survival < math.log(tau):
            return kept
    return len(log_odds)


def replay(steps: list, start: float | None, mid: float | None, costs: Costs) -> dict:
    """``steps`` are (accepted drafts, each kept draft's log-odds from its confidence, the
    same half way through). The starting cutoff drops drafts before the forward, the middle
    one those it left; None is no cut. The rate is against the same steps uncut."""
    tokens = lost = doomed = caught = rows = 0
    saved = 0.0
    for accepted, before, during in steps:
        count = len(before)
        first = count if start is None else survivors(before, start)
        kept = first if mid is None else survivors(during[:first], mid)
        tokens += 1 + accepted
        lost += max(accepted - kept, 0)
        saved += (count - first) * costs.row + (first - kept) * costs.mid
        rows += count - kept
        doomed += count - accepted
        caught += count - max(kept, accepted)
    time = len(steps) * costs.step
    return {
        "start": start,
        "mid": mid,
        "gain": (tokens - lost) / (time - saved) / (tokens / time) - 1.0,
        "doomed_caught": caught / doomed if doomed else 0.0,
        "tokens_lost": lost / tokens,
        "rows_dropped_per_step": rows / len(steps),
    }


def best_start(steps: list, costs: Costs) -> float | None:
    return max((None, *TAUS), key=lambda tau: replay(steps, tau, None, costs)["gain"])


def best_mid(steps: list, start: float | None, costs: Costs) -> float:
    return max(TAUS, key=lambda tau: replay(steps, start, tau, costs)["gain"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rank", type=int, default=63, help="lens columns; one more is the direction")
    parser.add_argument("--row-ms", type=float, default=2.0, help="a live row less a dead row")
    parser.add_argument("--step-ms", type=float, default=25.9)
    args = parser.parse_args()

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if (args.rank + 1) % 32 or 256 % (args.rank + 1):
        parser.error("--rank must be 31, 63, 127 or 255")

    # -- the recorded steps ------------------------------------------------------------
    parts: dict[str, list] = {}
    layers = checkpoint = None
    offset = 0
    for directory in args.captures:
        for path in sorted(directory.rglob("steps-*.safetensors")):
            with safe_open(str(path), framework="pt") as handle:
                meta = handle.metadata()
                if layers is None:
                    layers, checkpoint = meta["layers"], meta["checkpoint"]
                if (meta["layers"], meta["checkpoint"]) != (layers, checkpoint):
                    raise SystemExit(f"{path} was recorded with other layers or another checkpoint")
                for name in handle.keys():
                    tensor = handle.get_tensor(name)
                    if name == "shape":
                        tensor[:, 0] += offset
                    parts.setdefault(name, []).append(tensor)
        offset += 1_000_000  # request numbers restart with every recording
    if layers is None:
        raise SystemExit("no recorded steps")
    if args.checkpoint.resolve().name != checkpoint:
        raise SystemExit(f"the steps were recorded on {checkpoint}, not {args.checkpoint.resolve().name}")
    states = torch.cat(parts["states"], dim=1)
    final, ids, confidence, cut, sampled, shape = (
        torch.cat(parts[name]) for name in ("final", "ids", "confidence", "cut", "sampled", "shape")
    )
    layers = [int(layer) for layer in layers.split(",")]
    rows = shape[:, 1].long()
    first = torch.cumsum(rows, 0) - rows
    kept = torch.minimum(cut.long(), rows - 1)
    accepted = (sampled.long() - 1).clamp(min=0)
    accepted = torch.minimum(accepted, kept)
    held_out = shape[:, 0] % 4 == 3

    # Row r of a step decides draft r. Rows past the cut never ran whole.
    step_of = torch.repeat_interleave(torch.arange(len(rows)), kept + 1)
    place = torch.cat([torch.arange(n + 1) for n in kept.tolist()])
    row = first[step_of] + place
    train_row = ~held_out[step_of]

    # One entry a kept draft; known where every draft before it was accepted.
    is_draft = place < kept[step_of]
    d_step, d_place, d_row = step_of[is_draft], place[is_draft], row[is_draft]
    d_token = ids[d_row + 1].long()
    known = d_place <= accepted[d_step]
    label = (d_place < accepted[d_step]).float()
    prior = torch.logit(confidence[d_step, d_place].clamp(1e-6, 1 - 1e-6))
    fit = known & ~held_out[d_step]
    print(json.dumps({
        "steps": len(rows), "held_out_steps": int(held_out.sum()),
        "requests": int(shape[:, 0].unique().numel()), "drafts_labelled": int(known.sum()),
        "kept_per_step": round(float(kept.float().mean()), 3),
        "accepted_per_step": round(float(accepted.float().mean()), 3),
    }))

    # -- the LM head and its metric ------------------------------------------------------
    index = json.loads(next(args.checkpoint.glob("*.index.json")).read_text())["weight_map"]
    with safe_open(str(args.checkpoint / index["head.weight"]), framework="pt") as handle:
        head = handle.get_tensor("head.weight").float()
    hidden = head.shape[1]
    metric = head.T @ head
    metric += 1e-6 * metric.diagonal().mean() * torch.eye(hidden)
    lower = torch.linalg.cholesky(metric)

    def logistic(features, target, l2=1.0):
        """Newton's method; every feature standardized so one penalty fits all."""
        mean, std = features.mean(0), features.std(0).clamp(min=1e-6)
        x = torch.cat([(features - mean) / std, torch.ones(len(features), 1)], 1).double()
        y = target.double()
        w = torch.zeros(x.shape[1], dtype=torch.double)
        penalty = torch.full_like(w, l2)
        penalty[-1] = 0.0
        for _ in range(30):
            p = torch.sigmoid(x @ w)
            grad = x.T @ (p - y) + penalty * w
            info = (x * (p * (1 - p)).unsqueeze(1)).T @ x + torch.diag(penalty + 1e-9)
            step = torch.linalg.solve(info, grad)
            w -= step
            if float(step.abs().max()) < 1e-8:
                break
        w = w.float()
        slope = w[:-1] / std
        return slope, float(w[-1] - (slope * mean).sum())

    def ridge(x, y, scale):
        gram = x.T @ x
        gram += scale * gram.diagonal().mean() * torch.eye(gram.shape[0])
        return torch.linalg.solve(gram, x.T @ y)

    places = torch.nn.functional.one_hot(d_place, MAX_DRAFTS).float()[:, 1:]

    counts = kept.tolist()

    def replayable(before, during, mask):
        """The steps of one side of the split; one that kept no draft still takes its time."""
        before, during, at, steps = before.tolist(), during.tolist(), 0, []
        for step, count in enumerate(counts):
            if bool(held_out[step]) == mask:
                steps.append((int(accepted[step]), before[at : at + count], during[at : at + count]))
            at += count
        return steps

    def area(z):
        """The chance a draft that was accepted scores above one that was not, held out."""
        test = known & held_out[d_step]
        ranks = torch.empty(int(test.sum())).scatter_(
            0, z[test].argsort(), torch.arange(1.0, int(test.sum()) + 1)
        )
        good = label[test] > 0
        n_good, n_bad = int(good.sum()), int((~good).sum())
        return (float(ranks[good].double().sum()) - n_good * (n_good + 1) / 2) / max(n_good * n_bad, 1)

    def show(name, layer, z, report, **more):
        print(json.dumps({"layer": layer, "predictor": name, "auc": round(area(z), 4), **{
            key: value if value is None else round(value, 4) for key, value in {**report, **more}.items()
        }}))

    features = torch.cat([prior.unsqueeze(1), places], 1)
    slope, intercept = logistic(features[fit], label[fit])
    start_z = features @ slope + intercept
    costs = Costs(args.step_ms, args.row_ms, 0.0)
    start = best_start(replayable(start_z, start_z, False), costs)
    base = replay(replayable(start_z, start_z, True), start, None, costs)
    show("confidence", None, start_z, base)

    def judge(name, layer, features, costs):
        slope, intercept = logistic(features[fit], label[fit])
        z = features @ slope + intercept
        mid = best_mid(replayable(start_z, z, False), start, costs)
        report = replay(replayable(start_z, z, True), start, mid, costs)
        report["over_start"] = (1 + report["gain"]) / (1 + base["gain"]) - 1
        show(name, layer, z, report)
        return report, slope, intercept

    winner = None
    for number, layer in enumerate(layers):
        # The tapped layer itself still runs whole; the layers after it do not.
        costs = Costs(args.step_ms, args.row_ms, args.row_ms * (LAYERS - 1 - layer) / LAYERS)
        x = states[number][row].float()
        x = x / x.pow(2).mean(1, keepdim=True).sqrt()
        y = final[row].float()
        x_mean, y_mean = x[train_row].mean(0), y[train_row].mean(0)
        draft_x = x[is_draft]

        # The LM head on the layer's state as it is: the draft's logit under the best one.
        margin = torch.empty(len(draft_x))
        for lo in range(0, len(draft_x), 2048):
            logits = draft_x[lo : lo + 2048] @ head.T
            token = d_token[lo : lo + 2048].unsqueeze(1)
            margin[lo : lo + 2048] = logits.gather(1, token).squeeze(1) - logits.amax(1)
        judge("lens", layer, torch.cat([margin.unsqueeze(1), prior.unsqueeze(1), places], 1), costs)

        # Final state from this one, then the directions the LM head can see of it.
        weights = ridge(x[train_row] - x_mean, y[train_row] - y_mean, 1e-2)
        guess = (x[train_row] - x_mean) @ weights @ lower
        _, vectors = torch.linalg.eigh(guess.T @ guess)
        top = vectors[:, -args.rank :]
        projection = weights @ lower @ top
        table = head @ torch.linalg.solve_triangular(lower.T, top, upper=True)
        centre = head @ y_mean
        lens = ((draft_x - x_mean) @ projection * table[d_token]).sum(1) + centre[d_token]

        # How hard the position is: one direction, each half of the requests scored by the
        # other half's fit so the logistic step sees honest values.
        def direction(mask):
            target = label[mask] - label[mask].mean()
            return ridge(draft_x[mask] - x_mean, target, 1.0)

        half = shape[d_step, 0] % 8 < 4
        w = direction(fit)
        hard = (draft_x - x_mean) @ w
        for mine, other in ((fit & half, fit & ~half), (fit & ~half, fit & half)):
            hard[mine] = (draft_x[mine] - x_mean) @ direction(other)
        report, slope, intercept = judge(
            "probe", layer,
            torch.cat([lens.unsqueeze(1), hard.unsqueeze(1), prior.unsqueeze(1), places], 1), costs,
        )
        if winner is None or report["over_start"] > winner[0]["over_start"]:
            full = torch.cat([projection, (slope[1] * w).unsqueeze(1)], 1)
            winner = (report, layer, {
                "projection": full.T.contiguous().to(torch.bfloat16),
                "offset": (x_mean @ full).contiguous(),
                "table": torch.cat([slope[0] * table, (slope[0] * centre).unsqueeze(1)], 1)
                .contiguous().to(torch.bfloat16),
                "gain": slope[2:3].clone(),
                "bias": torch.cat([torch.zeros(1), slope[3:]]) + intercept,
            })

    report, layer, tensors = winner
    passed = report["over_start"] >= MIN_GAIN
    print(json.dumps({"best_layer": layer, "tau": report["mid"], "passed": passed,
                      "over_start": round(report["over_start"], 4)}))
    if args.out and passed:
        import hashlib

        save_file(tensors, str(args.out), metadata={
            "format": "mid-cut-1", "layer": str(layer), "checkpoint": checkpoint,
        })
        digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
        print(json.dumps({"probe": str(args.out), "sha256": digest, "tau": report["mid"]}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

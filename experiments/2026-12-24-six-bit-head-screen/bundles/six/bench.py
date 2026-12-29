"""The output head with a 6-bit first pass against the 8-bit one, on real steps.

Both sides run the serving code: the image's ``vocab.py`` (8 bits) and this branch's
(6 bits, mounted beside it). Inputs are head states saved from served traffic, a step at
a time, and every rank's real shard of the head is built.

- ``greedy``: the best token, against each rank's own best score;
- ``greedy4``: the best four, which production's sink check asks greedy steps for;
- ``sampled``: the sampled winner, against the best of all ranks, up to 64 rows.

``left`` lines count the vocabulary rows still read at full precision, on the rank with
the most. ``time`` lines are the whole head and its first pass alone, with a cold L2
cache, on the slowest rank of each step.

Exit 0 when 6 and 8 bits pick the same tokens with the same scores in every step, and the
greedy ones match the full-precision head.
"""

import hashlib
import importlib.util
import json
import os
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from spark_ds41.sampling.greedy_verification import vocab_parallel_pairs
from spark_ds41.tilelang import vocab as eight

RANKS, WORDS, K = 4, 32320, 5120
MAX_STEPS, TIMED_STEPS, REPEATS = 1200, 24, 5
BANDS = ((1, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 127))
CASES = ("greedy", "greedy4", "sampled")
DEVICE = "cuda"


def branch_vocab():
    """This branch's module, named by its content: the kernel index goes by module name."""
    path = Path("/b/six_bit_vocab.py")
    name = "spark_ds41.tilelang.vocab_" + hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "screen_row_bytes"):
        raise SystemExit("this checkout's vocab.py has no 6-bit table: check out the branch")
    if hasattr(eight, "screen_row_bytes"):
        raise SystemExit("the image already reads 6 bits: use one built before this change")
    return module


def load_steps() -> list[torch.Tensor]:
    steps = []
    for path in sorted(Path("/head-inputs").glob("head-inputs-*.pt")):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["shard"] > 0:  # the first shard holds the warm-up
            steps += saved["calls"]
    if not steps:
        raise SystemExit("no captured head inputs in /head-inputs")
    return steps[:: max(1, len(steps) // MAX_STEPS)][:MAX_STEPS]


def load_heads(modules: dict) -> dict:
    """``{side: [a prepared head a rank]}``; both sides share the packed weights."""
    snapshot = Path(os.environ["DS41F_SNAPSHOT"])
    files = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    name = next(key for key in ("head.weight", "lm_head.weight") if key in files)
    with safe_open(snapshot / files[name], framework="pt", device="cpu") as shard:
        weight = shard.get_tensor(name).clone().to(device=DEVICE, dtype=torch.bfloat16)
    if tuple(weight.shape) != (RANKS * WORDS, K):
        raise SystemExit(f"unexpected head {tuple(weight.shape)}")
    heads = {side: [] for side in modules}
    for part in weight.chunk(RANKS):
        packed = eight.pack_bf16_weight(part.clone())
        for side, module in modules.items():
            head = SimpleNamespace(
                weight=packed.values,
                weight_exception_rows=packed.exception_rows,
                weight_exception_entries=packed.exception_entries,
                weight_row_offsets=packed.row_offsets,
                packed_bf16_in_features=K,
                packed_bf16_exponent_base=packed.exponent_base,
                tilelang_vocab_dtype=torch.float32,
            )
            module.prepare_packed_head(head, torch.float32)
            heads[side].append(head)
    return heads


def draw(rows: int) -> dict:
    """The sampling settings of a step: temperatures 1.0 and 0.7, and one greedy request."""
    return dict(
        expanded_idx_mapping=torch.arange(rows, device=DEVICE) % 4,
        temperature=torch.tensor([1.0, 1.0, 0.7, 0.0], device=DEVICE),
        seeds=torch.tensor([0, 101, 20202, 99991], device=DEVICE),
        pos=torch.arange(rows, device=DEVICE),
    )


class Side:
    def __init__(self, module, heads):
        self.module, self.heads = module, heads

    def left(self, rank: int) -> int:
        """The rows the last call read at full precision."""
        return int(self.heads[rank]._tilelang_vocab_greedy_scratch[8].item())

    def first_pass(self, rank: int, x: torch.Tensor) -> None:
        self.module.screen_head_base(self.heads[rank], x)

    def greedy(self, rank: int, x: torch.Tensor, top_k: int) -> torch.Tensor:
        found = self.module.project_head_greedy_pairs(
            self.heads[rank], x, vocab=WORDS, vocab_start=rank * WORDS, top_k=top_k
        )
        return found[1] if top_k > 1 else found[:, :2]

    def sampled(self, rank: int, x: torch.Tensor, step: dict, gather) -> torch.Tensor:
        return self.module.project_head_coupled_pairs(
            self.heads[rank], x, vocab=WORDS, vocab_start=rank * WORDS,
            tp_size=RANKS, all_gather_fn=gather, **step,
        )[:, :2]

    def cuts(self, x: torch.Tensor, step: dict) -> torch.Tensor:
        """Every rank's certified lower bounds, as serving's all-gather joins them."""
        found = []
        for rank in range(RANKS):
            self.sampled(rank, x, step, lambda low: found.append(low.clone()) or low)
        return torch.cat(found, dim=-1)

    def run(self, case: str, rank: int, x: torch.Tensor, step: dict, cuts) -> torch.Tensor:
        if case == "sampled":
            return self.sampled(rank, x, step, lambda _: cuts)
        return self.greedy(rank, x, 4 if case == "greedy4" else 1)


def winner(pairs: list[torch.Tensor]) -> torch.Tensor:
    """The best (score, token) of all ranks, the lower token on a tie. A rank that cannot
    win may stop early, so its own pair can depend on the table."""
    scores, tokens = torch.stack(pairs).unbind(-1)
    best = scores.amax(0)
    return torch.stack((best, torch.where(scores == best, tokens, float("inf")).amin(0)), dim=-1)


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def band_of(rows: int):
    return next(band for band in BANDS if band[0] <= rows <= band[1])


def count(sides: dict, steps: list[torch.Tensor]) -> int:
    left = {(case, band): {side: [] for side in sides} for case in CASES for band in BANDS}
    wrong = {"6bit_against_8bit": 0, "6bit_against_full_head": 0}
    for saved in steps:
        x = saved.to(DEVICE)
        rows, step = len(x), draw(len(x))
        for case in CASES:
            if case == "sampled" and rows > 64:
                continue
            results = {}
            for name, side in sides.items():
                cuts = side.cuts(x, step) if case == "sampled" else None
                results[name], most = [], 0
                for rank in range(RANKS):
                    results[name].append(side.run(case, rank, x, step, cuts).clone())
                    most = max(most, side.left(rank))
                left[case, band_of(rows)][name].append(most)
            if case == "sampled":
                results = {name: [winner(pairs)] for name, pairs in results.items()}
            for a, b in zip(results["8bit"], results["6bit"]):
                wrong["6bit_against_8bit"] += not same(a, b)
            if case == "greedy":
                for rank, found in enumerate(results["6bit"]):
                    logits = eight.project_head(sides["8bit"].heads[rank], x)
                    best = vocab_parallel_pairs(logits, WORDS, rank * WORDS, tp_size=1)
                    wrong["6bit_against_full_head"] += not same(found, best[:, :2])
    for (case, band), sides_left in left.items():
        line = {"left": case, "rows": band, "steps": len(sides_left["8bit"])}
        for name, values in sides_left.items():
            if values:
                values = sorted(values)
                line[name] = {
                    "p50": values[len(values) // 2],
                    "p90": values[int(len(values) * 0.9)],
                    "max": values[-1],
                    "mb_mean": round(
                        (WORDS * K * (6 if name == "6bit" else 8) / 8
                         + statistics.fmean(values) * K * 1.5) / 1e6, 1),
                }
        print(json.dumps(line), flush=True)
    print(json.dumps({"calls_that_differ": wrong}), flush=True)
    return sum(wrong.values())


def speed(sides: dict, steps: list[torch.Tensor]) -> None:
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=DEVICE)

    def microseconds(launch) -> float:
        flush.zero_()
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        launch()
        end.record()
        torch.cuda.synchronize()
        return begin.elapsed_time(end) * 1e3

    names = list(sides)
    for band in BANDS:
        chosen = [step for step in steps if band[0] <= len(step) <= band[1]]
        chosen = chosen[:: max(1, len(chosen) // TIMED_STEPS)][:TIMED_STEPS]
        for case in ("first_pass", *CASES):
            if not chosen or (case == "sampled" and band[0] > 64):
                continue
            slowest = {name: [] for name in names}
            for saved in chosen:
                x, step = saved.to(DEVICE), draw(len(saved))
                cuts = {
                    name: side.cuts(x, step) if case == "sampled" else None
                    for name, side in sides.items()
                }
                times = {name: [[] for _ in range(RANKS)] for name in names}
                for repeat in range(REPEATS + 1):
                    for rank in range(RANKS):
                        for name in names[:: 1 if repeat % 2 else -1]:
                            side = sides[name]
                            taken = microseconds(
                                lambda: side.first_pass(rank, x) if case == "first_pass"
                                else side.run(case, rank, x, step, cuts[name])
                            )
                            if repeat:
                                times[name][rank].append(taken)
                for name in names:
                    slowest[name].append(max(map(statistics.median, times[name])))
            saved_us = [a - b for a, b in zip(slowest["8bit"], slowest["6bit"])]
            print(json.dumps({
                "time": case, "rows": band, "steps": len(chosen),
                "us_mean": {n: round(statistics.fmean(v), 1) for n, v in slowest.items()},
                "saved_us": {
                    "mean": round(statistics.fmean(saved_us), 1),
                    "least": round(min(saved_us), 1),
                    "most": round(max(saved_us), 1),
                },
                "steps_slower": sum(value < 0 for value in saved_us),
            }), flush=True)


def main() -> int:
    torch.cuda.set_device(0)
    six = branch_vocab()
    steps = load_steps()
    print(json.dumps({"steps": len(steps), "tokens": sum(map(len, steps))}), flush=True)
    heads = load_heads({"8bit": eight, "6bit": six})
    sides = {"8bit": Side(eight, heads["8bit"]), "6bit": Side(six, heads["6bit"])}
    wrong = count(sides, steps)
    speed(sides, steps)
    return 0 if wrong == 0 else 1


if __name__ == "__main__":
    with torch.inference_mode():
        sys.exit(main())

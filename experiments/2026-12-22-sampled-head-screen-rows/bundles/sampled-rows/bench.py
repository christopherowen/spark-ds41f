"""The sampled head at 8 to 96 rows: full projection against the 8-bit first pass.

Inputs are head states saved from served traffic (2026-12-22-head-screen-4bit/capture).
Every rank's real shard is built, so the screen prunes against the best of all ranks, as
in serving. The all-gather that shares that best is not timed.

- ``full``: the 12-bit projection, then the sampled winner (today above 16 rows);
- ``screen``: ``project_head_coupled_pairs`` (today up to 16 rows).

Exit 0 when both name the same winner with the same score in every row of every batch.
"""

import json
import os
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from spark_ds41.sampling.tilelang_sampling import coupled_shard_pair_and_topk
from spark_ds41.tilelang import vocab

RANKS, REPEATS, BATCHES = 4, 25, 100
ROWS = (8, 16, 17, 24, 32, 48, 64, 96)
DEVICE = "cuda"


def shards():
    snapshot = Path(os.environ["DS41F_SNAPSHOT"])
    files = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    name = next(key for key in ("head.weight", "lm_head.weight") if key in files)
    with safe_open(snapshot / files[name], framework="pt", device="cpu") as shard:
        head = shard.get_tensor(name).clone().to(device=DEVICE, dtype=torch.bfloat16)
    for weight in head.chunk(RANKS):
        packed = vocab.pack_bf16_weight(weight.clone())
        layer = SimpleNamespace(
            weight=packed.values,
            weight_exception_rows=packed.exception_rows,
            weight_exception_entries=packed.exception_entries,
            weight_row_offsets=packed.row_offsets,
            packed_bf16_in_features=weight.shape[1],
            packed_bf16_exponent_base=packed.exponent_base,
            tilelang_vocab_dtype=torch.float32,
        )
        vocab.prepare_packed_head(layer, torch.float32)
        yield layer


def states():
    calls = []
    for path in sorted(Path("/head-inputs").glob("head-inputs-*.pt")):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["shard"] > 0:  # the first shard holds the warm-up
            calls += saved["calls"]
    if not calls:
        raise SystemExit("no captured head inputs in /head-inputs")
    return torch.cat(calls).to(DEVICE)


def winner(pairs):
    """The best (score, token) of all ranks; the lower token on a tie."""
    scores = torch.stack([p[:, 0] for p in pairs])
    tokens = torch.stack([p[:, 1] for p in pairs])
    best = scores.amax(0)
    return best, torch.where(scores == best, tokens, float("inf")).amin(0)


def main() -> int:
    torch.cuda.set_device(0)
    vocab._CERT_MAX_ROWS = max(ROWS)
    layers = list(shards())
    n = int(layers[0].weight.shape[0])
    pool = states()
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=DEVICE)
    temps = torch.tensor([1.0, 1.0, 0.7, 0.0], device=DEVICE)
    seeds = torch.tensor([0, 101, 20202, 99991], device=DEVICE)
    generator = torch.Generator().manual_seed(0)
    same = True

    def full(rank, x, draw):
        logits = vocab.project_head(layers[rank], x)
        return coupled_shard_pair_and_topk(logits, n, rank * n, *draw)

    def screen(rank, x, draw, gather):
        slots, temperature, seed, pos = draw
        return vocab.project_head_coupled_pairs(
            layers[rank], x, vocab=n, vocab_start=rank * n, expanded_idx_mapping=slots,
            temperature=temperature, seeds=seed, pos=pos, tp_size=RANKS, all_gather_fn=gather,
        ).clone()

    def cuts(x, draw):
        """Each rank's certified lower bounds, as the all-gather would join them."""
        found = []
        for rank in range(RANKS):
            screen(rank, x, draw, lambda low: found.append(low.clone()) or low)
        return torch.cat(found, dim=-1)

    for rows in ROWS:
        slots = torch.arange(rows, device=DEVICE) % len(temps)
        wrong = 0
        for batch in range(BATCHES):
            x = pool[torch.randint(len(pool), (rows,), generator=generator).to(DEVICE)]
            draw = (slots, temps, seeds, torch.arange(rows, device=DEVICE) + 1000 * batch)
            joined = cuts(x, draw)
            a = winner([full(rank, x, draw) for rank in range(RANKS)])
            b = winner([screen(rank, x, draw, lambda _: joined) for rank in range(RANKS)])
            wrong += int(((a[0] != b[0]) | (a[1] != b[1])).sum())
        same &= wrong == 0

        run = {"full": lambda: full(0, x, draw), "screen": lambda: screen(0, x, draw, lambda _: joined)}
        samples = {name: [] for name in run}
        for repeat in range(REPEATS + 1):
            for name in list(run)[:: 1 if repeat % 2 else -1]:
                flush.zero_()
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                run[name]()
                end.record()
                torch.cuda.synchronize()
                if repeat:
                    samples[name].append(begin.elapsed_time(end) * 1e3)
        median = {name: statistics.median(times) for name, times in samples.items()}
        print(json.dumps({
            "rows": rows, "batches": BATCHES, "rows_that_differ": wrong,
            "us": {name: round(value, 1) for name, value in median.items()},
            "us_min_max": {k: [round(min(v), 1), round(max(v), 1)] for k, v in samples.items()},
            "saved_us": round(median["full"] - median["screen"], 1),
        }), flush=True)
    return 0 if same else 1


if __name__ == "__main__":
    with torch.inference_mode():
        sys.exit(main())

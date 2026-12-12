"""One CUDA worker per TP rank, Gloo used only for the test collectives."""
import argparse
import os

import numpy as np
import torch
import torch.distributed as dist

from spark_ds41.sampling import tilelang_copy as copy
from spark_ds41.sampling import tilelang_inputs as inputs
from spark_ds41.sampling import tilelang_rejection as rs
from screen import ARMS, WIDTH, budget, manager

N = 8
SHARD = 256
PROBS = np.array([.63, .24, .13])
LENGTH = 49152


def compile_only():
    i, j, f = torch.int64, torch.int32, torch.float32
    keys = [
        (copy.copy_index_kernel, copy.copy_index_key(i)),
        (copy.copy_match_kernel, copy.copy_match_key(16, WIDTH, i)),
        (copy.copy_alloc_kernel, copy.copy_alloc_key(WIDTH, 5, WIDTH, i)),
        (copy.copy_apply_kernel, copy.copy_apply_key(WIDTH, 5, i)),
        (inputs.assign_draft_budget_kernel, inputs.assign_draft_budget_key(WIDTH, i)),
        (inputs.adaptive_offsets_kernel, inputs.adaptive_offsets_key(WIDTH + 1, i)),
        (rs.local_stats_shard_kernel, rs.local_stats_shard_key(f, i, i, j, 4)),
        (rs.resample_shard_pair_kernel, (1,)),
    ]
    for cut in (False, True):
        keys.extend([
            (inputs.combine_sampled_and_draft_tokens_kernel, inputs.combine_key(WIDTH, 1, cut, "int64")),
            (rs.verify_shard_kernel, rs.verify_shard_key(i, i, i, 3, WIDTH, cut)),
            (rs.resample_shard_kernel, rs.resample_key(f, i, i, i, 4, cut)),
            (rs.insert_shard_resampled_kernel, (3, "int64", cut)),
        ])
    for fn, args in keys:
        fn.target = {"kind": "cuda", "arch": "sm_121a"}
        assert fn(*args) is not None
    print(len(keys), "kernel specializations compiled")


def gather(x):
    cpu = x.contiguous().cpu()
    peers = [torch.empty_like(cpu) for _ in range(3)]
    dist.all_gather(peers, cpu)
    return torch.cat(peers, dim=-1).to(x.device)


def agree(x):
    chunks = gather(x).chunk(3, dim=-1)
    assert all(torch.equal(chunks[0], y) for y in chunks[1:]), "rank disagreement"


def proposals():
    # Repeated remote prefix with an identical suffix in even slots. Odd
    # slots have no match. The continuation is a valid draft from each shard.
    rng = np.random.default_rng(411)
    history = rng.integers(10, SHARD, (N, LENGTH), dtype=np.int32)
    tokens = np.arange(WIDTH) % 3 * SHARD
    for start in range(1024, LENGTH-copy._RECENT_WINDOW-96, 160):
        history[::2, start:start+64] = history[::2, -64:]
        history[::2, start+64:start+64+WIDTH] = tokens
    h = torch.as_tensor(history, device="cuda")
    idx = torch.arange(N, device="cuda")
    length = torch.full((N,), LENGTH, device="cuda", dtype=torch.int32)
    def zeros(*size, dtype=torch.int32):
        return torch.zeros(size, device="cuda", dtype=dtype)

    cursor = zeros(N, copy.INDEX_STATE_COLUMNS)
    cursor[:, 1] = 1
    table = zeros(N, copy.HASH_TABLE_WIDTH)
    sources = zeros(N, copy.CHUNKS, dtype=torch.int64)
    copy.copy_index(idx, h, length, cursor, table)
    copy.copy_match(idx, h, length, sources, 16, WIDTH, cursor, table)
    agree(sources)
    state = zeros(N, copy.STATE_COLUMNS)
    chosen = zeros(N, copy.CHOSEN_COLUMNS)
    estimates = zeros(N, dtype=torch.float32)
    copy.copy_alloc(idx, length, sources, zeros(N), zeros(N), zeros(N), state,
                    zeros(N, 2, dtype=torch.float32), chosen, estimates, zeros(N),
                    16, WIDTH, 5, WIDTH, cursor)
    agree(chosen)
    draft = zeros(N, WIDTH, dtype=torch.int64)
    conf = zeros(N, WIDTH, dtype=torch.float32)
    ds = torch.tensor(tokens[:5], device="cuda").repeat(N, 1)
    current = torch.tensor([.95,.01,.9,.42,.8,.25,.9,.55], device="cuda")
    copy.copy_apply(idx, h, chosen, estimates, state, ds, current[:, None].repeat(1, 5),
                    draft, conf, torch.empty_like(conf))
    agree(draft)
    assert torch.all(state[::2, 1] == WIDTH) and torch.all(state[1::2, 1] == 0)
    return draft, conf


def prepare(arm, draft, conf, case):
    stale = np.full((N, WIDTH), .95, dtype=np.float32)
    stale[::2] = .89 if case == "flat" else .98
    m = manager(arm, stale, conf, device="cuda")
    if case == "flat":
        # Isolate host eligibility by making a row free. Stale copy survival
        # crosses .2 after 13 positions, while current scores stay high.
        m.row_cost = 0.0
    if case == "tau0":
        m.dead_rows_tau = 0.0
    widths = np.array([WIDTH, 5] * 4)
    b = budget(m, widths)
    idx = torch.arange(N, device="cuda")
    cu, starts, _, expanded, local = m.reallocate_drafts([str(i) for i in range(N)], idx)
    agree(cu)
    ids = torch.empty(N+b, dtype=torch.int32, device="cuda")
    pad = torch.zeros_like(ids, dtype=torch.bool)
    dead = m.dead_row_args(pad, N, padded_rows=N+b)
    inputs.combine_sampled_and_draft_tokens(
        ids, idx, torch.ones_like(idx), starts, LENGTH + cu.diff(),
        torch.ones_like(cu[:-1]), draft, cu, torch.empty_like(ids, dtype=torch.int64),
        1, dead,
    )
    agree(ids)
    cut = None if dead is None else dead.cut
    live = m.get_verified_draft_counts(N, cut).clone()
    agree(live)
    assert torch.equal(pad, local > live[expanded])
    assert torch.equal(ids[local > 0].long(), draft[expanded[local > 0], local[local > 0].long()-1])
    assert (live > 5).any(), "test must exercise wide copy verification"
    if case == "tau0":
        assert cut is None and torch.equal(live, cu.diff() - 1)
    elif ARMS[arm][1]:
        assert (live < cu.diff()-1).any() and (live == 0).any()
    return ids.long(), cu.diff(), live, cut, local


def sample(rank, flat, lengths, live, cut, local, seed_start, trials, physical):
    req = torch.arange(N, device="cuda").repeat_interleave(lengths.long())
    keep = local <= live[req] if physical else torch.ones_like(local, dtype=torch.bool)
    widths = live + 1 if physical else lengths
    cu = torch.nn.functional.pad(widths.repeat(trials).cumsum(0, dtype=torch.int32), (1, 0))
    idx = torch.arange(N*trials, device="cuda")
    expanded = idx.repeat_interleave(widths.repeat(trials).long())
    positions = local[keep].repeat(trials)
    logits = torch.full((len(positions), SHARD), -float("inf"), device="cuda")
    logits[:, 0] = float(np.log(PROBS[rank]))
    if not physical:
        logits[positions > live[expanded % N]] = float("nan")
    return rs.verify_and_resample_from_shards(
        logits, flat[keep].repeat(trials), cu, LENGTH + positions.long(),
        idx, expanded, positions, torch.ones(len(idx), device="cuda"),
        idx + seed_start, WIDTH, rank * SHARD, 3*SHARD, 3,
        all_gather_fn=gather, dead_row_cut=None if physical or cut is None else cut.repeat(trials),
    )


def run():
    assert dist.get_world_size() == 3
    rank = dist.get_rank()
    draft, conf = proposals()
    cases = [(case, arm) for case in ("calibrated", "flat") for arm in ARMS]
    cases.append(("tau0", "both"))
    totals = {}
    for case, arm in cases:
        batch = prepare(arm, draft, conf, case)
        admitted = int(batch[1].sum().item()) - N
        totals[case, arm] = admitted
        hist = np.zeros((N, WIDTH+1, 3), dtype=np.int64)
        for start in range(0, 16384, 128):
            args = (rank, *batch, 100000 + start*N, 128)
            sampled, counts = sample(*args, physical=False)
            reference, expected = sample(*args, physical=True)
            assert torch.equal(counts, expected)
            valid = torch.arange(WIDTH+1, device="cuda") < counts[:, None]
            assert torch.equal(sampled[valid], reference[valid])
            agree(sampled.masked_fill(~valid, -1))
            ids = sampled[valid].cpu().numpy()
            assert np.all((ids % SHARD == 0) & (ids >= 0) & (ids < 3*SHARD))
            req, pos = np.nonzero(valid.cpu().numpy())
            np.add.at(hist, (req % N, pos, ids // SHARD), 1)
        expected = hist.sum(-1, keepdims=True)*PROBS
        use = expected.min(-1) >= 10
        chi = ((hist[use]-expected[use])**2 / expected[use]).sum(-1)
        assert chi.max() < 36, (arm, chi.max())
        if rank == 0:
            print(case, arm, "admitted", admitted, "live", batch[2].tolist(),
                  "max chi2", chi.max(), flush=True)
    assert totals["flat", "both"] == totals["flat", "host"]
    assert totals["flat", "device"] == totals["flat", "neither"]
    assert totals["flat", "both"] < totals["flat", "device"], totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-only", action="store_true")
    if parser.parse_args().compile_only:
        compile_only()
    else:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("gloo")
        try:
            run()
        finally:
            dist.destroy_process_group()

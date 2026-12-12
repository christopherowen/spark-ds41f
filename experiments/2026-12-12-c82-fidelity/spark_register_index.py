"""Release-only reconstruction of index selection at two known register queries.

No expected labels are supplied to this probe. Compare sorted selections with a
separate dense calculation. Print counts and ranks only. No tensors are saved.
"""
import functools
import importlib.abc
import importlib.machinery
import json
import sys

MODULE = "spark_ds41.tilelang.attention"
# Visible query length -> source assignment position from the pinned register.
SITES = {262124: 163663, 1048461: 1048188}


def unpack(packed, scale, torch):
    """Expand E2M1 nibbles (low nibble first) and four UE8M0 scales."""
    values = (0., .5, 1., 1.5, 2., 3., 4., 6.)
    signs = values + tuple(-v for v in values)
    table = torch.tensor(signs, device=packed.device, dtype=torch.float32)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    factors = torch.exp2(scale.reshape(-1, 4, 1).float() - 127)
    return (table[codes].reshape(-1, 4, 32) * factors).reshape(-1, 128)


def reconstruct(q, scales, weights, pool, pages, page_size, length, torch):
    """Read logical keys from the actual cache and independently rescore all visible keys."""
    queries = unpack(q, scales, torch)
    parts = []
    memory = pool.view(torch.uint8)
    for start in range(0, length, 8192):
        at = torch.arange(start, min(start + 8192, length), device=q.device)
        physical = pages[at // page_size].long().unsqueeze(1)
        within = (at % page_size).unsqueeze(1)
        data = memory[physical, within * 64 + torch.arange(64, device=q.device)]
        exp = memory[physical, page_size * 64 + within * 4 + torch.arange(4, device=q.device)]
        keys = unpack(data, exp, torch)
        dots = (keys @ queries.T).bfloat16()
        terms = (dots.relu() * weights.reshape(1, -1)).bfloat16()
        parts.append(terms.float().sum(dim=-1).bfloat16())
    return torch.cat(parts)


def best(scores, count):
    return scores.argsort(descending=True, stable=True)[:count].sort().values


def blocks(scores, torch):
    """Max per eight, including an incomplete newest block, pinned before top-k."""
    padded = torch.nn.functional.pad(scores, (0, -len(scores) % 8), value=-float("inf"))
    maxima = padded.reshape(-1, 8).amax(dim=1)
    maxima[-1] = float("inf")
    return best(maxima, 2048)


def compare(torch, length, source, full, computed, selected, groups, count, publishing):
    known = groups[groups >= 0].long()
    positions = (known[:, None] * 8 + torch.arange(8, device=full.device)).flatten()
    positions = positions[positions < length]
    domain = torch.arange(length, device=full.device) if publishing else positions
    observed = computed[:len(domain)]
    oracle = full[domain]
    chosen = selected.long()
    from_device = domain[best(observed, 512)]
    from_reference = domain[best(oracle, 512)]
    if len(known) != 2048:
        raise ValueError(f"{length}: expected 2048 blocks, got {len(known)}")
    record = (chosen >= source - 3) & (chosen <= source + 1)
    return dict(
        count_error=int(count) - len(positions),
        bad_blocks=int((known != blocks(computed[:length], torch)).sum()) if publishing else 0,
        source_block=bool((positions == source).any()),
        strict_larger=int((full > full[source]).sum()),
        record_tokens=int(record.sum()), assignment=bool((chosen == source).any()),
        score_differences=int((oracle != observed).sum()),
        nonfinite=int((~torch.isfinite(observed)).sum()),
        sorting_errors=int((chosen != from_device).sum()),
        dense_differences=int((chosen != from_reference).sum()),
        independent_blocks=int((known != blocks(full, torch)).sum()) if publishing else 0,
    )


def attach(module):
    torch = module.torch
    layer = module.DeepseekV41TileLangAttention
    plan = module.IndexerV41Plan
    run_chunk = layer._index_chunk
    run_plan = plan.run
    active = None

    @functools.wraps(run_chunk)
    def chunk(self, *args, **kwargs):
        nonlocal active
        previous = active
        active = self.layer_id
        try:
            return run_chunk(self, *args, **kwargs)
        finally:
            active = previous

    @functools.wraps(run_plan)
    def run(self, data, scales, weights, pool, pages, lengths, cap,
            candidates=None, candidate_lengths=None, **kwargs):
        result = run_plan(self, data, scales, weights, pool, pages, lengths, cap,
                          candidates, candidate_lengths, **kwargs)
        if active is None or active < 20 or torch.cuda.is_current_stream_capturing():
            return result
        selected, scores = result
        # Audit a fixed visible length, independently of rank and chunk boundaries.
        # All rows, including earlier ones in the same chunk, have causal scores.
        for i, n in enumerate(lengths.tolist()):
            if n in SITES:
                source = SITES[n]
                publishing = self.candidate_blocks
                groups = kwargs["candidate_out"] if publishing else candidates
                counts = kwargs["candidate_out_lengths"] if publishing else candidate_lengths
                full = reconstruct(data[i], scales[i], weights[i], pool,
                                   pages[i], self.page_size, n, torch)
                stats = compare(torch, n, source, full, scores[i], selected[i],
                                groups[i], counts[i], publishing)
                print("REGISTER_INDEX " + json.dumps(dict(
                    layer=active, length=n, rows=len(lengths), **stats)), flush=True)
        return result

    layer._index_chunk = chunk
    plan.run = run


class Monitor(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        loader = spec.loader
        original = loader.exec_module

        def load(module):
            original(module)
            attach(module)

        loader.exec_module = load
        return spec


def install():
    if MODULE in sys.modules:
        raise RuntimeError("index monitor must load before the attention layer")
    if not any(isinstance(item, Monitor) for item in sys.meta_path):
        sys.meta_path.insert(0, Monitor())

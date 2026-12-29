"""Measurement only: which experts the next layers will ask for, if the model runs ahead on the experts in memory.

On one Spark a decode step is a list of pieces: captured graphs, and between them the calls that run eagerly, one of
them the experts of each layer. With /cache/names-ahead/mode present, ``replay`` runs some stretches of that list twice.
Before the experts of a layer it keeps what is live there, runs the list on with ``dry`` experts (those in memory only, no
read, no slot changes hands), keeps the routes that every layer then chooses, puts the memory back and runs the step
as always. The dry routes are the names; the routes of the true run show which of them are right.

Kinds of steps, in turns: "plain" (nothing extra: the timeline of a step as it is), "short" (a dry run of ``STRIDE`` layers
from every ``STRIDE``-th layer; the first one moves from step to step) and "whole" (one dry run to the end of the model, from layer 0, 8, 16 or 24 in
turns, and the tokens that come out of it: how far such a run could tell which drafts are right).
A capture's first step, and then one step in ``CHECK_EVERY``, is a "check" step: the true run is repeated without and with a dry run
before it, and all allocated GPU memory is compared by checksums. Such steps count for nothing else. A capture gets other dry runs only
after a check without a fault, and none any more after ``TRIES`` checks with one.
While /cache/names-ahead/off exists every step is plain, so that the same questions can be asked without dry runs.

One pickle per step in /cache/names-ahead/steps.pkl:
    t, kind, rows, seats, ends (the step's requests, in the order of their rows), requests (id -> seat), prompt (it holds prompt rows)
    layers  [view, routes known, matrices 1 and 3 there, matrix 2 there, missing experts not asked for, missing experts on their way];
            times are time.perf_counter(), 0 if the layer did not wait
    drive   the reader's own counters at the beginning and at the end of the step
    routes  [layer, row, 6] of the true run (-1: a dead row), missing: per layer the experts not in memory
    today   the look-ahead's guess for the layer after each layer [layer, row, 8] and its scores, made in the true run
    runs    the dry runs: first (the layer whose experts were the first dry ones), names [layers, row, 6] for the layers after it and their weights,
            guess and score [layers, row, 8] (the look-ahead's guess from the dry rows, for one more layer each), held (bits: expert in memory
            when the run began, [40, 384]), coming (view, expert: being read at that time), ms_experts and ms_next [layers]: the GPU's time for
            the dry experts of a layer and for the pieces from there to the next layer's routes, ms_extra: its time for keeping and putting back
    tokens  what the step's rows hold [row], and final: what comes out of the true run, as ``final`` of a dry run that went to the end: the likeliest
            token of each row, its log probability, that of the second, and that of the token which the next row holds. "short" steps have it from a late layer
    check   on check steps: see ``_check``. The step's own lists are those of its first true run

While /cache/names-ahead/routes exists, whole conversations are kept as well, one pickle after the other in /cache/names-ahead/routes.pkl:
    ("layer", time, view, "decode" or "prompt", the routes [rows, 6] (above ``ALL_ROWS`` rows the experts used), the missing experts)
    ("source", time, the requests' slots, for each where its copy starts, the drafts offered and those after them, the drafts, each one's tokens so far),
              after the drafter: the rows of the next step stand in the order of its slots
"""
import os
import pickle
import time

import numpy as np
import torch

DIR = "/cache/names-ahead"
MODE = os.path.exists(f"{DIR}/mode")
STRIDE = 8
CHECK_EVERY = 64
TRIES = 4
ROWS = 64  # rows of a step that are kept
ALL_ROWS = 4096  # rows of a layer that are kept in routes.pkl
MOST_KEPT = 256 << 20  # bytes: more live memory than this at a layer, and nothing is run twice
CHUNK = 16 << 20  # bytes that one checksum covers

_dry = None  # the dry run under way
_step = None  # the record of the step under way
_steps = 0
_file = _routes_file = None
_whole = False  # routes.pkl is written in this step
_names = _weights = _keep = _keep_check = _odd = None
_events: list = []
_more: list[torch.Tensor] = []  # memory outside the graph pools that a dry run was seen to change; it is put back as well
_cache_at: list[int] | None = None


class Points:
    """Where the experts of the layers are in a capture's list, and the graph memory that is live there."""

    def __init__(self):
        self.at: list[int] = []
        self.views: list = []
        self.live: list[list[tuple[int, int]]] = []
        self.clean, self.faults = False, 0
        self.tokens = self.logits = None  # by the number of rows: the tokens of a step's rows, and the logits after it


# --- memory


def _view(address: int, size: int, device: torch.device) -> torch.Tensor:
    storage = torch._C._construct_storage_from_data_pointer(address, device, size)
    return torch.empty(0, dtype=torch.uint8, device=device).set_(storage, 0, (size,))


def _blocks() -> list[tuple[bool, int, int]]:
    """All allocated blocks: (in a graph pool, address, size)."""
    out = []
    for segment in torch.cuda.memory_snapshot():
        graph = tuple(segment.get("segment_pool_id", (0, 0))) != (0, 0)
        for b in segment["blocks"]:
            if b["state"] == "active_allocated":
                out.append((graph, int(b["address"]), int(b["size"])))
    return out


def merged(blocks) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for address, size in sorted(blocks):
        if out and out[-1][0] + out[-1][1] == address:
            out[-1] = (out[-1][0], out[-1][1] + size)
        else:
            out.append((address, size))
    return out


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.current_stream().synchronize()


def _mark():
    """A time stamp on the GPU, behind the work that has been launched."""
    if not torch.cuda.is_available():
        return time.perf_counter()
    event = _events.pop() if _events else torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _ms(a, b) -> float:
    return (b - a) * 1e3 if isinstance(a, float) else a.elapsed_time(b)


def _guess_of(view):
    """The look-ahead that guesses, in this layer, the experts of the next."""
    return view.__dict__.get("_names_ahead_guess")


def _extras(points) -> list[torch.Tensor]:
    """What a piece changes for good besides the caches: the look-ahead's corrections, its last guess, and ``_more``."""
    out, seen = list(_more), {t.data_ptr() for t in _more}
    for view in points.views:
        for name in ("shift", "raw"):
            t = getattr(_guess_of(view), name, None)
            if t is not None and t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                out.append(t)
    return out


class Kept:
    """The memory that is live before the experts of a layer: kept on the GPU, and put back as often as needed."""

    def __init__(self, pool, points, first: int, room: torch.Tensor):
        tensors = [_view(a, n, room.device) for a, n in points.live[first]]
        tensors += [t.view(-1).view(torch.uint8) for t in _extras(points)]
        self.pairs, at = [], 0
        for t in tensors:
            self.pairs.append((t, room[at : at + t.numel()]))
            at += t.numel()
        for t, kept in self.pairs:
            kept.copy_(t)
        # The routes lie in memory that the CPU reads and that all layers share.
        staged = (pool._topk_stage_i32_host, pool._topk_stage_i64_host)
        self.staged = [(t, t.clone()) for t in staged if t is not None]

    def back(self) -> None:
        """Once the GPU is done with the dry run: the shared memory is the CPU's to write."""
        for t, kept in self.pairs:
            t.copy_(kept)
        for t, kept in self.staged:
            t.copy_(kept)


def _room(points, old, device):
    need = max(sum(n for _, n in live) for live in points.live)
    need += sum(t.numel() * t.element_size() for t in _extras(points))
    if old is not None and old.numel() >= need:
        return old
    return torch.empty(need, dtype=torch.uint8, device=device)


def checksums(blocks: list[tuple[int, int]], device: torch.device) -> np.ndarray:
    """One 64-bit number for each block: the sum of its words, each times an odd number of its own."""
    global _odd
    if _odd is None or _odd.device != device:
        g = torch.Generator().manual_seed(1)
        _odd = (torch.randint(-(2**62), 2**62, (CHUNK // 8,), generator=g) * 2 + 1).to(device)
    sums, owner = [], []
    for i, (address, size) in enumerate(blocks):
        v = _view(address, size, device)
        head = v[: size // 8 * 8].view(torch.int64)
        for k in range(0, head.numel(), CHUNK // 8):
            part = head[k : k + CHUNK // 8]
            sums.append((part * _odd[: part.numel()]).sum() * (2 * (k // (CHUNK // 8)) + 1))
            owner.append(i)
        if size % 8:
            tail = v[size // 8 * 8 :].to(torch.int64)
            sums.append((tail * _odd[-tail.numel() :]).sum())
            owner.append(i)
    out = np.zeros(len(blocks), np.int64)
    if sums:
        np.add.at(out, owner, torch.stack(sums).cpu().numpy())
    return out


# --- hooks


def captured(slot_cache, next_lookahead) -> None:
    """While a list is captured, from inside the call that runs the experts of a layer."""
    if not MODE or getattr(slot_cache, "nowait_decode", False):
        return
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    capture = BreakableCUDAGraphCapture.current()
    if capture is None:
        return
    points = capture.__dict__.setdefault("_names_ahead", Points())
    before = capture.__dict__.get("_names_ahead_before", frozenset())
    points.at.append(len(capture.segments))
    points.views.append(slot_cache)
    points.live.append(merged((a, n) for graph, a, n in _blocks() if graph and (a, n) not in before))
    slot_cache.__dict__["_names_ahead_guess"] = None if next_lookahead is None else next_lookahead[0]


def final(model, input_ids, hidden) -> None:
    """While a list is captured, at its end: ``hidden`` is what the model's head gets."""
    if not MODE or input_ids is None:
        return
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    capture = BreakableCUDAGraphCapture.current()
    points = None if capture is None else capture.__dict__.get("_names_ahead")
    if points is None:
        return

    def seen(t):  # without a reference that would keep the graph's memory in use
        address, shape, dtype, device = t.data_ptr(), t.shape[1:], t.dtype, t.device
        width = t.element_size() * shape.numel()
        assert t.is_contiguous()
        return lambda rows: _view(address, rows * width, device).view(dtype).view(rows, *shape)

    ids, state = seen(input_ids), seen(hidden[0] if isinstance(hidden, tuple) else hidden)
    head = getattr(model, "compute_logits_local", None) or model.compute_logits
    points.tokens = lambda rows: ids(rows).cpu().numpy().copy()
    points.logits = lambda rows: head(state(rows))


def _outcome(points, tokens) -> dict:
    """The likeliest token after each row, its log probability and the second one's, and that of the token that the next row holds."""
    p = points.logits(len(tokens)).float().log_softmax(-1)
    top = p.topk(2)
    after = torch.from_numpy(np.append(tokens[1:], 0).astype(np.int64)).to(p.device)
    values = torch.cat([top.values, p.gather(-1, after[:, None])], 1).cpu().numpy().astype(np.float32)
    return dict(token=top.indices[:, 0].cpu().numpy().astype(np.int32), first=values[:, 0], second=values[:, 1], next=values[:, 2])


def dry(slot_cache, plan, x, topk_ids, topk_weights, output, workspace, shared) -> bool:
    """In place of a layer's experts: True if a dry run is under way and this did its part of it."""
    run = _dry
    if run is None:
        return False
    run.stamps.append(_mark())
    k, n = run.count, min(ROWS, topk_ids.shape[0])
    if k:
        _names[k - 1, :n].copy_(topk_ids[:n])
        _weights[k - 1, :n].copy_(topk_weights[:n])
    run.count += 1
    if run.count <= run.layers:
        plan.run(
            x,
            topk_ids,
            topk_weights,
            slot_cache.weights,
            output,
            workspace=workspace,
            shared=shared,
            expert_to_slot=slot_cache.expert_to_slot_gpu,
            wait_w2=None,
        )
        run.stamps.append(_mark())
    return True


def layer(view, routes, missing, coming: int) -> None:
    """The true run: a layer's routes are known and nothing has been done about them yet."""
    if _step is not None:
        _step["layers"].append([view.view_id, time.perf_counter(), 0.0, 0.0, len(missing) - coming, coming])
        _step["routes"].append(np.array(routes[:ROWS], np.int16))
        _step["missing"].append(np.array(missing, np.int16))


def _write_route(record, new_step: bool = False) -> None:
    global _whole, _routes_file
    if new_step:
        _whole = MODE and os.path.exists(f"{DIR}/routes")
    if not _whole:
        return
    record = record()
    if _routes_file is None:
        _routes_file = open(f"{DIR}/routes.pkl", "ab", buffering=1 << 20)
    pickle.dump(record, _routes_file, protocol=5)
    _routes_file.flush()


def routes(view, kind: str, ids) -> None:
    """Every layer of a prompt or a decode step, before anything is done about its missing experts."""

    def record():
        used = np.unique(ids[(ids >= 0) & (ids < view.num_experts)])
        kept = np.array(ids if len(ids) <= ALL_ROWS else used, np.int16)
        return "layer", time.perf_counter(), view.view_id, kind, kept, used[view.expert_to_slot_np[used] < 0].astype(np.int16)

    if MODE and not view.nowait_decode:
        _write_route(record, new_step=view.view_id == 0)


def source(slots, states, chosen, drafts) -> None:
    """After the drafter: whose rows come next, with which tokens, and where copied drafts come from."""

    def record():
        at = slots.tolist()
        lengths = states.total_len.gpu.tolist()
        tokens = [states.all_token_ids.gpu[i, : lengths[i]].cpu().numpy().astype(np.int32) for i in at]
        return "source", time.perf_counter(), np.array(at), chosen.cpu().numpy(), drafts.cpu().numpy().astype(np.int32), tokens

    if MODE:
        _write_route(record, new_step=True)


def there(part: int) -> None:
    """The true run: the CPU has waited for matrices 1 and 3 (part 0) or for matrix 2 (part 1) of the layer."""
    if _step is not None and _step["layers"]:
        _step["layers"][-1][2 + part] = time.perf_counter()


# --- steps


class Run:
    def __init__(self, layers: int):
        self.layers, self.count, self.stamps = layers, 0, []


def _drive(pool) -> dict:
    reader = getattr(pool, "_reader", None)
    return {} if reader is None else dict(pool._mod.stats(reader))


def _guesses(points, first: int, count: int, rows: int):
    """The look-ahead's guesses made in the layers from ``first`` on, as they lie in the memory it shares with the CPU."""
    e, s = np.full((count, rows, 8), -1, np.int16), np.zeros((count, rows, 8), np.float16)
    for k in range(count):
        predictor = _guess_of(points.views[first + k])
        if predictor is not None:
            a, b = (t.numpy()[:rows, :8] for t in (predictor._pinned_topk_host, predictor._pinned_score_host))
            e[k, : len(a), : a.shape[1]], s[k, : len(b), : b.shape[1]] = a, b
    return e, s


def _dry_run(capture, points, first: int, layers: int, pool, kept: Kept) -> dict:
    """``layers`` layers from the experts of layer ``first`` on, without what is not in memory. The live memory is as before when it returns.
    Up to the last layer it goes on through that one's experts to the end of the list."""
    global _dry, _names, _weights
    rows, device = min(ROWS, _step["rows"]), kept.pairs[0][1].device
    if _names is None or len(_names) < len(points.at):
        _names = torch.zeros((len(points.at), ROWS, 6), dtype=torch.int16, device=device)
        _weights = torch.zeros((len(points.at), ROWS, 6), dtype=torch.float16, device=device)
    held = np.stack([np.packbits(v.expert_to_slot_np >= 0) for v in points.views])
    coming = [(int(v), int(e)) for v, e in pool.bg_inflight_map]
    end_of_list = first + layers == len(points.at) - 1
    _dry = run = Run(layers + end_of_list)
    try:
        for segment in capture.segments[points.at[first] : None if end_of_list else points.at[first + layers] + 1]:
            segment()
    finally:
        _dry = None
    outcome = _outcome(points, points.tokens(rows)) if end_of_list and points.logits is not None else None
    names, weights = (t[:layers, :rows].cpu().numpy().copy() for t in (_names, _weights))
    _sync()
    guess, score = _guesses(points, first + 1, layers, rows)
    end = _mark()
    kept.back()
    done = _mark()
    _sync()
    s = run.stamps  # before and after the experts of each layer, and before those of the last
    out = dict(
        first=first, names=names, weights=weights, guess=guess, score=score, held=held, coming=coming,
        ms_experts=np.array([_ms(s[2 * k], s[2 * k + 1]) for k in range(layers)], np.float32),
        ms_next=np.array([_ms(s[2 * k + 1], s[2 * k + 2]) for k in range(layers)], np.float32),
        ms_extra=_ms(end, done), final=outcome,
    )
    if not isinstance(end, float):
        _events.extend([*s, end, done])
    return out


def _caches() -> list[int]:
    """Where the caches of keys and values begin."""
    global _cache_at
    if _cache_at is None:
        import gc

        modules = [m for m in gc.get_objects() if isinstance(m, torch.nn.Module)]
        found = [t for m in modules for k, t in vars(m).items() if k.endswith("cache") and isinstance(t, torch.Tensor)]
        _cache_at = sorted({t.untyped_storage().data_ptr() for t in found if t.numel()})
    return _cache_at


def _owners(spans, device) -> dict[int, torch.Tensor]:
    """By the place in ``spans``: a tensor of Python's that owns the block."""
    import gc

    where, out = {a: i for i, (a, _) in enumerate(spans)}, {}
    for t in gc.get_objects():
        if type(t) is torch.Tensor and t.device == device and t.layout == torch.strided:
            i = where.get(t.untyped_storage().data_ptr())
            if i is not None:
                out.setdefault(i, t)
    return out


def _check(capture, points, pool, kept: Kept) -> dict:
    """After a step's true run: once more without and once more with a dry run before it, all from the same live memory.

    Kinds of memory: "live" (graph memory live at the first layer's experts), "last" (the same at the last layer's: the final state),
    "cache" (keys and values), "graph" (other graph memory in use), "other" (all else but the slots, scratch among it).

    again  blocks that differ between the first true run and its repetition: what a repetition alone changes
    trace  blocks that differ between the two repetitions: what the dry run left behind
    routes whether all layers of the three true runs chose the same experts
    back   how many blocks differ before a dry run and after it with its memory put back. "live" must be 0; the true run writes the others again
    clean  the routes are the same, "live" is 0, and neither again nor trace has anything but "other"
    others shapes of the "other" blocks in back; the small ones are put back from now on (added)
    """
    device = kept.pairs[0][1].device
    checksums([], device)  # its numbers are allocated before the blocks are listed
    own = {t.untyped_storage().data_ptr() for t in (_names, _weights, _odd, _keep, _keep_check) if t is not None}
    named = [("live", a, n) for a, n in points.live[0]] + [("last", a, n) for a, n in points.live[-1]]
    caches = _caches()
    for graph, a, n in _blocks():
        if a not in own:
            named.append(("cache" if any(a <= c < a + n for c in caches) else "graph" if graph else "other", a, n))
    kind, spans = [k for k, _, _ in named], [(a, n) for _, a, n in named]
    differ = lambda x, y: [int(i) for i in np.flatnonzero(x != y)]
    say = lambda which: [(kind[i], spans[i][1]) for i in which]

    def true_run():
        for name in ("layers", "routes", "missing"):
            _step[name] = []
        for segment in capture.segments[points.at[0] :]:
            segment()
        _sync()
        return checksums(spans, device), _step["routes"]

    first, routes = checksums(spans, device), [_step["routes"]]
    kept.back()
    second, r = true_run()
    routes.append(r)
    kept.back()
    before = checksums(spans, device)
    run = _dry_run(capture, points, 0, len(points.at) - 1, pool, kept)
    after = checksums(spans, device)
    third, r = true_run()
    routes.append(r)
    same = all(len(r) == len(routes[0]) and all(np.array_equal(x, y) for x, y in zip(r, routes[0])) for r in routes)
    again, trace, back = differ(first, second), differ(second, third), differ(before, after)
    others, added = [i for i in back if kind[i] == "other"], []
    owners = _owners([spans[i] for i in others], device) if others else {}
    for k, t in owners.items():
        if spans[others[k]][1] <= 64 << 20 and sum(m.numel() for m in _more) < MOST_KEPT:
            whole = t.untyped_storage()  # held from now on, so that its memory stays its own
            _more.append(torch.empty(0, dtype=torch.uint8, device=device).set_(whole, 0, (whole.nbytes(),)))
            added.append(k)
    counts = {k: sum(kind[i] == k for i in back) for k in ("live", "last", "graph", "cache", "other")}
    return dict(
        clean=same and not counts["live"] and all(kind[i] == "other" for i in again + trace), again=say(again), trace=say(trace), routes=same, back=counts,
        others=[(spans[i][1], tuple(owners[k].shape) if k in owners else None, k in added) for k, i in enumerate(others)][:40],
        blocks={k: (kind.count(k), sum(n for q, _, n in named if q == k)) for k in dict.fromkeys(kind)}, layers=len(run["names"]),
    )


def kind_of(step: int, off: bool) -> str:
    return "plain" if off or step % 4 == 0 else "whole" if step % 4 == 2 else "short"


def firsts(kind: str, step: int, layers: int) -> dict[int, int]:
    """Which layers a dry run starts at, and how many layers it goes. The last layer has none after it."""
    if kind == "whole":
        first = step // 4 % 4 * STRIDE if layers > 4 * STRIDE else 0
        return {first: layers - 1 - first}
    if kind == "short":
        return {k: min(STRIDE, layers - 1 - k) for k in range(step // 2 % STRIDE, layers - 1, STRIDE)}
    return {}


def replay(capture) -> None:
    """In place of the capture's own ``replay``."""
    global _step, _steps, _keep, _keep_check
    from spark_ds41.expert_slots.cache import GlobalExpertSlotPool

    points, pool = capture.__dict__.get("_names_ahead"), GlobalExpertSlotPool.get_active_pool()
    if points is None or len(points.at) < 2 or pool is None or pool.pair_ends is None or not len(pool.pair_ends):  # the drafter's, or the warm-up
        for segment in capture.segments:
            segment()
        return
    prompt = bool(pool.counts_prompt or pool.runs_prompt)
    live = max(sum(n for _, n in blocks) for blocks in points.live)
    off = prompt or live > MOST_KEPT or points.faults >= TRIES or os.path.exists(f"{DIR}/off")
    kind = kind_of(_steps, off)
    check = not off and (not points.clean or _steps % CHECK_EVERY == 2)
    starts = {points.at[0]: (0, 0)} if check else {points.at[k]: (k, n) for k, n in firsts(kind, _steps, len(points.at)).items()}
    _steps += not prompt
    record = _step = dict(
        t=time.perf_counter(), kind="check" if check else kind, rows=int(pool.pair_ends[-1]), seats=pool.pair_seats.copy(), ends=pool.pair_ends.copy(),
        requests=dict(pool._pair_seat_of), prompt=prompt, live=live, layers=[], routes=[], missing=[], runs=[],
        drive=[_drive(pool)],
    )
    device = points.views[0].expert_to_slot_gpu.device
    try:
        for i, segment in enumerate(capture.segments):
            if i in starts:
                _sync()  # the routes of this layer are in the memory that the CPU reads
                _keep = _room(points, _keep, device)
                if check:
                    _keep_check = _room(points, _keep_check, device)
                    kept = Kept(pool, points, 0, _keep_check)
                else:
                    first, layers = starts[i]
                    a = _mark()
                    kept_here = Kept(pool, points, first, _keep)
                    b = _mark()
                    run = _dry_run(capture, points, first, layers, pool, kept_here)
                    run["ms_extra"] += _ms(a, b)
                    _step["runs"].append(run)
            segment()
        _sync()
        _step["end"] = time.perf_counter()
        _step["drive"].append(_drive(pool))
        if not prompt:
            _step["today"] = _guesses(points, 0, len(points.at), min(ROWS, _step["rows"]))
        if any(run["final"] is not None for run in _step["runs"]):
            _step["tokens"] = points.tokens(min(ROWS, _step["rows"]))
            _step["final"] = _outcome(points, _step["tokens"])
        if check:
            counted = {k: _step[k] for k in ("layers", "routes", "missing")}
            found = _check(capture, points, pool, kept)
            record.update(counted, check=found)
            points.clean, points.faults = found["clean"], points.faults + (not found["clean"])
            print("names_ahead check:", {k: v for k, v in found.items() if k != "others"}, "more", len(_more), flush=True)
    finally:
        _step = None
    _write(record)


def _write(record) -> None:
    global _file
    if _file is None:
        _file = open(f"{DIR}/steps.pkl", "ab", buffering=1 << 20)
    pickle.dump(record, _file, protocol=5)
    _file.flush()


if MODE:
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture as _Capture

    _enter = _Capture.__enter__

    def _entered(capture):
        # What other captures keep in the graph pools is not this one's to write.
        capture._names_ahead_before = frozenset((a, n) for graph, a, n in _blocks() if graph)
        return _enter(capture)

    _Capture.__enter__ = _entered
    _Capture.replay = replay

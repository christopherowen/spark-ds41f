"""For this experiment only: which half of the DRAM the engine's memory lies in, told by timing, while nothing runs.

arm.sh puts it into the engine of a boot named look-*, with halves.py beside it as look_halves.py. It waits for the file
/cache/ds41_kv_nvme/look and writes look.json there. Kind A is the half that holds more of the W1/W3 tiles.
"""
import collections, gc, json, logging, os, threading, time

import numpy as np
import torch

from . import look_halves as halves

logger = logging.getLogger("vllm.look")
DIR, PIECE = "/cache/ds41_kv_nvme", 2 << 20


def start(pool):
    if pool._mapped_arrays:
        halves._kernel()  # before TileLang's cache is frozen
        threading.Thread(target=_wait, args=(pool,), daemon=True).start()


def _wait(pool):
    while not os.path.exists(f"{DIR}/look"):
        time.sleep(0.2)
    try:
        with torch.inference_mode(), torch.cuda.device(pool.device):
            found = _look(pool)
    except Exception as error:
        logger.exception("look failed")
        found = dict(error=repr(error))
    with open(f"{DIR}/look.json.new", "w") as f:
        json.dump(found, f, indent=1)
    os.replace(f"{DIR}/look.json.new", f"{DIR}/look.json")


def _names():
    names = {}
    for module in [m for m in gc.get_objects() if isinstance(m, torch.nn.Module)]:
        for name, t in [*module._parameters.items(), *module._buffers.items(), *vars(module).items()]:
            if isinstance(t, torch.Tensor) and t.is_cuda:
                names[t.untyped_storage().data_ptr()] = f"{type(module).__name__}.{name}"
    return names


def _look(pool):
    gc.unfreeze()  # vLLM freezes what exists after the start, and get_objects leaves that out
    arrays = [(a._base.value, a.body) for a in pool._mapped_arrays]
    per_slot = [body // pool.mapped_slots for _, body in arrays]
    segments = [(s["address"], s["address"] + s["total_size"]) for s in torch.cuda.memory_snapshot()]
    names, others = _names(), {}
    for t in [t for t in gc.get_objects() if isinstance(t, torch.Tensor) and t.is_cuda]:
        s = t.untyped_storage()
        at, n = s.data_ptr(), s.nbytes()
        if n >= 2 * PIECE and any(lo <= at and at + n <= hi for lo, hi in segments):
            others[at] = (n, names.get(at, f"{tuple(t.shape)} {t.dtype}"))
    pieces = lambda at, n: np.arange(-(-at // PIECE) * PIECE, (at + n) // PIECE * PIECE, PIECE, dtype=np.int64)
    groups = [pieces(*a) for a in arrays] + [pieces(at, n) for at, (n, _) in others.items()]
    where = np.concatenate(groups)
    known = halves.two_kinds(np.concatenate(groups[: len(arrays)]), device=pool.device)
    if known is None:
        return dict(error="no two halves")
    score = halves.compare(where, known, sweeps=8, device=pool.device)
    each = np.split(score, np.cumsum([g.size for g in groups])[:-1])
    if (each[0] > 0).mean() < 0.5:
        score, each = -score, [-e for e in each]
    out = dict(slots=[], others=[], unsure=float((np.abs(score) < 0.01).mean()))
    tiles = []
    for (base, body), n, e in zip(arrays, per_slot, each):
        a = e > 0
        out["slots"].append(dict(bytes_a_slot=n, gib=round(body / 2**30, 2), share_a=round(float(a.mean()), 4),
                                 map="".join("A" if p > 0.98 else "B" if p < 0.02 else str(int(p * 10)) for p in (c.mean() for c in np.array_split(a, max(1, body >> 29))))))
        if n > 4 << 20:
            at = (pieces(base, body) - base) // n
            tiles.append(np.bincount(at, a, pool.mapped_slots) / np.maximum(1, np.bincount(at, minlength=pool.mapped_slots)))
    kind = lambda s: np.where(s > 0.9, "A", np.where(s < 0.1, "B", "m"))
    out["w13_w2_of_slots"] = dict(collections.Counter(x + y for x, y in zip(kind(tiles[0]), kind(tiles[1]))))
    sums = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])
    for (n, name), e in zip(others.values(), each[len(arrays):]):
        if e.size:
            a, g = float((e > 0).mean()), sums[name]
            g[0] += 1; g[1] += n; g[2] += a * n; g[3] += max(a, 1 - a) * n
    out["others"] = [dict(name=k, tensors=c, gib=round(n / 2**30, 3), share_a=round(a / n, 3), purity=round(p / n, 3))
                     for k, (c, n, a, p) in sorted(sums.items(), key=lambda kv: -kv[1][1])][:60]
    n, a, p = (sum(g[i] for g in sums.values()) or 1 for i in (1, 2, 3))
    out["all_others"] = dict(gib=round(n / 2**30, 2), share_a=round(a / n, 3), purity=round(p / n, 3))
    return out

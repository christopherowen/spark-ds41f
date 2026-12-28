#!/usr/bin/env python3
"""Where the decode steps of an nsys trace spend their time: steps.py TRACE.sqlite...

Cuts the trace into steps at the head's screening kernel and into layers at the router. A moment with several
kernels running belongs to the one that started first, because a kernel launched early waits for the one before it;
a prefetch counts only where nothing else runs. A moment without a kernel is idle: before the experts of a layer
(the host reads the routes and picks slots), inside a layer that misses experts (the drive), or elsewhere."""
import collections, sqlite3, statistics, sys

EXPERT = 17 * 2**20  # bytes of one expert
# bytes a step reads, from the checkpoint: 40 layers of the model
WEIGHTS = dict(wqa_wkv=.36e9, wq_b=1.68e9, wo_a=1.34e9, wo_b=1.68e9, shared=1.42e9, engram=.31e9)


def label(name, state):
    if name == "l2_prefetch_kernel":
        return "prefetch alone"
    if state["part"] != "model":
        return state["part"]
    if name.startswith("engram") or (name == "gemm_mxfp8_kernel" and state["engram"]):
        state["engram"] = name == "engram_rows_step_kernel"
        return "engram"
    if name == "gemm_mxfp8_kernel":
        if state["routed"]:
            return "shared"
        state["gemm"] += 1
        return {1: "wqa_wkv", 2: "wq_b"}.get(state["gemm"], "wo_b")
    if name == "gemm_mxfp8_grouped_cast_kernel":
        return "wo_a"
    if name.startswith("activation"):
        return "shared"
    if name.startswith("moe_"):
        return "experts"
    if name.startswith("mhc"):
        return "mhc"
    if name.startswith(("router", "Kernel2", "splitK", "gemm_packed")):
        return "router"
    if name.startswith(("indexer", "compress", "gemm_bf16", "gemm_splitk", "gemm_mxfp8_rope", "sparse_mla", "metadata",
                        "rope", "cache_writer")):
        return "attention itself and index"
    return "norms, casts, other"


def trace(path):
    d = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ker = d.execute("select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName order by k.start").fetchall()
    copies = d.execute("select start, end, bytes from CUPTI_ACTIVITY_KIND_MEMCPY where bytes > 65536 order by start").fetchall()
    cuts = [i for i, r in enumerate(ker) if r[2] == "vocab_screen_greedy_partials_kernel"]
    for a, b in zip(cuts, cuts[1:]):
        yield step(ker[a:b], ker[b][0], copies)


def step(ker, end, copies):
    t0 = ker[0][0]
    ms, state, layers = collections.Counter(), dict(part="head", gemm=0, routed=False, engram=False), []
    layer = None
    items = []
    for start, stop, name in ker:
        if name == "attention_front_kernel":
            state["part"] = "drafter"
        elif name == "copy_apply_kernel":
            state["part"] = "between steps"
        elif name == "engram_hash_kernel":
            state.update(part="between steps", next=True)
        elif state.get("next") and name.startswith("mhc"):
            state.update(part="model", next=False)
        if name == "engram_rows_step_kernel":
            state["engram"] = True
        if state["part"] == "model" and name.startswith("mhc") and state["routed"]:
            state.update(routed=False, gemm=0)
            if layer:
                layer["next"] = start
        what = label(name, state)
        if state["part"] == "model" and name == "router_lookahead_topk_kernel":
            layer = dict(router=stop, moe=None, missing=False)
            layers.append(layer); state["routed"] = True
        elif state["part"] == "model" and name == "moe_dispatch_kernel" and not state["routed"]:  # the last layer looks no further
            layer = dict(router=max(e for _, e, _ in items), moe=start, missing=False)
            layers.append(layer); state["routed"] = True
        elif state["routed"] and name.startswith("moe_"):
            layer["moe"] = layer["moe"] or start
            layer["missing"] |= name.startswith("moe_grouped")
        items.append((start, min(stop, end), what))
    near = [c for c in copies if t0 <= c[0] < end]
    busy = []  # the copies, joined where they overlap
    for x, y, _ in near:
        if busy and x <= busy[-1][1]:
            busy[-1][1] = max(busy[-1][1], y)
        else:
            busy.append([x, y])
    edges = sorted({t for s, e, _ in items for t in (s, e)} | {end})
    order, i, live = sorted(items), 0, []
    for a, b in zip(edges, edges[1:]):
        while i < len(order) and order[i][0] <= a:
            live.append(order[i]); i += 1
        live = [x for x in live if x[1] > a]
        real = [x for x in live if x[2] != "prefetch alone"]
        if live:
            ms[(real or live)[0][2]] += (b - a) / 1e6
            continue
        mid = (a + b) / 2
        ms["(of the idle time, a copy runs)"] += sum(max(0, min(b, y) - max(a, x)) for x, y in busy) / 1e6
        inside = next((l for l in layers if l["router"] <= mid < l.get("next", end)), None)
        if inside is None:
            ms["idle, elsewhere"] += (b - a) / 1e6
        elif inside["moe"] is None or mid < inside["moe"]:
            ms["idle, host after router" + (", layer misses" if inside["missing"] else ", nothing missing")] += (b - a) / 1e6
        else:
            ms["idle, in the experts" + (", layer misses" if inside["missing"] else ", nothing missing")] += (b - a) / 1e6
    return dict(ms=ms, total=(end - t0) / 1e6, layers=layers, copied=sum(c[2] for c in near), copy_ms=sum(c[1] - c[0] for c in near) / 1e6)


if __name__ == "__main__":
    steps = [s for path in sys.argv[1:] for s in trace(path)]
    n = len(steps)
    total = sum(s["total"] for s in steps) / n
    print(f"{n} steps, mean {total:.1f} ms, median {statistics.median(s['total'] for s in steps):.1f}; "
          f"layers a step {sum(len(s['layers']) for s in steps) / n:.1f}, without a miss {sum(not l['missing'] for s in steps for l in s['layers']) / n:.1f}; "
          f"copied {sum(s['copied'] for s in steps) / n / 1e9:.2f} GB, {sum(s['copied'] for s in steps) / n / EXPERT:.1f} experts, copies busy {sum(s['copy_ms'] for s in steps) / n:.1f} ms")
    mean = collections.Counter()
    for s in steps:
        for k, v in s["ms"].items():
            mean[k] += v / n
    for k, v in mean.most_common():
        gb = WEIGHTS.get(k)
        print(f"{k:45s} {v:7.2f} ms {100 * v / total:5.1f}%" + (f"  {gb / 1e9:5.2f} GB {gb / v / 1e6:6.0f} GB/s" if gb else ""))
    print(f"idle in all {sum(v for k, v in mean.items() if k.startswith('idle')):.2f} ms")
    for missing in (False, True):
        g = [(l["moe"] - l["router"]) / 1e6 for s in steps for l in s["layers"] if l["missing"] == missing and l["moe"]]
        if g:
            q = statistics.quantiles(g, n=10)
            print(f"router to experts, layers {'with' if missing else 'without'} a miss: {len(g)}, mean {statistics.mean(g):.3f} ms, 10/50/90% {q[0]:.3f}/{q[4]:.3f}/{q[8]:.3f}")

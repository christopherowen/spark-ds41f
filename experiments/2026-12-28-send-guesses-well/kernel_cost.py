"""usage: kernel_cost.py [ROWS]    GPU time of one layer's guess with the mounted spark_ds41: the router on the guessed state and the
choice of the experts, and, where it exists, the correction. No engine may run."""
import sys
import torch
from spark_ds41.expert_slots.cache import RouterLookaheadPredictor

rows = int(sys.argv[1]) if len(sys.argv) > 1 else 4
torch.manual_seed(1)
E, H, N, LAYERS = 384, 5120, 400, 39
gates = [torch.randn(E, H, device="cuda", dtype=torch.bfloat16) / 70 for _ in range(LAYERS)]
raw, preds = None, []
for g in gates:
    kw = dict(raw=raw) if raw is not None else {}
    preds.append(RouterLookaheadPredictor(g, torch.zeros(E, device="cuda"), top_k=6, max_rows=128, **kw))
    raw = getattr(preds[-1], "raw", None)
x = torch.randn(rows, H, device="cuda", dtype=torch.bfloat16)
partials = torch.randn(2, rows, E, device="cuda"); routes = torch.randint(0, E, (rows, 6), device="cuda")


def timed(f):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        [f(i) for i in range(LAYERS)]
    torch.cuda.synchronize(); a.record()
    for n in range(N):
        [f(i) for i in range(LAYERS)]
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / N


print(f"{rows} rows, {LAYERS} layers, ms a step: guess {timed(lambda i: preds[i].enqueue_captured_gpu(x)):.3f}")
if hasattr(preds[0], "learn_captured_gpu"):
    print(f"  correction {timed(lambda i: preds[i].learn_captured_gpu(partials, routes, rows)):.3f}")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(LAYERS):
            preds[i].enqueue_captured_gpu(x); preds[i].learn_captured_gpu(partials, routes, rows)
    print(f"  both in a graph {timed(lambda i: graph.replay() if i == 0 else None):.3f}")
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    for i in range(LAYERS):
        preds[i].enqueue_captured_gpu(x)
print(f"  guess in a graph {timed(lambda i: graph.replay() if i == 0 else None):.3f}")
if hasattr(preds[0], "learn_captured_gpu"):  # the guess in parts
    from spark_ds41.tilelang import expert_offload
    logits = torch.nn.functional.linear(x, gates[0]); p = preds[0]
    for name, f in (("  router", lambda i: torch.nn.functional.linear(x, gates[i])),
                    ("  choice", lambda i: expert_offload.router_lookahead_topk(logits, p._bias_f32_1d, p.shift, p.raw, p._pinned_topk_gpu, p._pinned_score_gpu, p._capture_k))):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(LAYERS):
                f(i)
        print(f"{name} in a graph {timed(lambda i: graph.replay() if i == 0 else None):.3f}")

"""usage: router_cost.py    What one more guess costs the GPU a layer: a router on 1 to 8 rows, its scores and its best eight,
alone and as one product with the next layers' routers stacked. Weights as large as the model's 40, so nothing stays cached."""
import time, torch
import torch.nn.functional as F
torch.set_grad_enabled(False)
W = torch.randn(40, 384, 5120, device="cuda", dtype=torch.bfloat16); B = torch.zeros(1152, device="cuda")
def one(x, w, b):
    s = torch.sqrt(F.softplus(F.linear(x, w).float())) + b
    return torch.topk(s.view(-1, 384), 8, sorted=False)[1]
def run(name, f, n=2000):
    for i in range(200): f(i)
    torch.cuda.synchronize(); t = time.perf_counter()
    for i in range(n): f(i)
    torch.cuda.synchronize(); return f"{name}: {1e3 * (time.perf_counter() - t) / n:.4f} ms"
for rows in (1, 3, 8):
    x = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16)
    print("rows", rows, run("product only", lambda i: F.linear(x, W[i % 40])), "|", run("one router", lambda i: one(x, W[i % 40], B[:384])), "|",
          run("two stacked", lambda i: one(x, W[i % 39 : i % 39 + 2].reshape(768, 5120), B[:768])), "|", run("three stacked", lambda i: one(x, W[i % 38 : i % 38 + 3].reshape(1152, 5120), B)), flush=True)

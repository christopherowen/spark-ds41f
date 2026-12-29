"""What the fits share: the unpacked recording, three folds by prompt, the checkpoint's tables, and small fits. DATA is the folder of unpack.py, MODEL the checkpoint."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from text import *

MODEL, DEV, W = os.environ.get("MODEL", "/model"), os.environ.get("DEV", "cuda"), int(os.environ.get("WIDTH", 5120))
TURNS = float(os.environ.get("TURNS", 1))  # less than 1 only for a trial of the scripts
t0 = time.time()
say = lambda *a: print(f"[{time.time() - t0:6.1f}]", *a, flush=True)
index = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
# On 64 KiB pages a GPU that reads the pages of a mapped file can hang for good, so nothing mapped goes to the GPU: both functions copy first.
def tensor(name):
    with safe_open(f"{MODEL}/{index[name]}", "pt") as f: return f.get_tensor(name).clone()
bf = lambda a: torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16).to(DEV)
at_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEV)
unit = lambda x: F.normalize(x.float(), dim=-1) * x.shape[-1] ** 0.5
def inputs(l, rows=slice(None)):
    """Router inputs of main layer l: [position, row, width], as bf16 on the GPU."""
    return bf(np.array(np.load(f"{DATA}/x{l:02d}.npy", mmap_mode="r")[rows]))
def logistic(X, y, pen=1e-2, rounds=30):
    X, y = X.double(), y.double(); w = torch.zeros(X.shape[1], device=X.device, dtype=torch.float64); eye = torch.eye(X.shape[1], device=X.device, dtype=torch.float64)
    for _ in range(rounds):
        p = torch.sigmoid(X @ w); step = torch.linalg.solve((X * (p * (1 - p)).clamp_min(1e-6)[:, None]).T @ X + pen * eye, X.T @ (p - y) + pen * w); w = w - step
        if step.abs().max() < 1e-7: break
    return w
def ridge(X, Y, pens, held):
    """Least squares with the penalty that does best on ``held`` (X, Y): its error, the penalty, the map."""
    G = (X.T @ X).double(); R = (X.T @ Y).double(); eye = torch.eye(len(G), device=X.device, dtype=torch.float64); best = None
    for pen in pens:
        B = torch.linalg.solve(G + eye * pen * G.diagonal().mean(), R).float(); err = float(((held[0] @ B - held[1]) ** 2).mean())
        if best is None or err < best[0]: best = (err, pen, B)
    return best

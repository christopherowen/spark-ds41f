"""usage: fitted.py RECORDING.pkl CLIENT.json MODEL_DIR OUT.json    How small can the offline correction of guess.py (c) be?

c adds a fitted matrix of 5,120 x 384 numbers a layer to the next layer's router. Here it is cut to a low rank (reduced-rank
regression), and always gets b's moving average on top. Reported on the held-back prompts, for the next layer.
"""
import json, sys
import numpy as np
import torch

OUT = sys.argv[4]
sys.argv = [sys.argv[0], *sys.argv[1:4], "/tmp"]
source = open(__file__.replace("fitted.py", "guess.py")).read().split("RATES = (0.1, 0.3, 0.5)")[0]
exec(compile(source, "guess.py", "exec"))

index = [torch.from_numpy(r).to(DEV) for r in step_rows]
test_rows, fit = torch.from_numpy(np.flatnonzero(row_test)).to(DEV), torch.from_numpy(fit_rows).to(DEV)
results = []
for rank in (0, 4, 8, 16, 32, 64, 128, E):
    right = 0.0; by_layer = []
    for L in range(nL - 1):
        T = L + 1; x = bf(state[L]); true = bf(state[T]) @ gate[T].T; W = fix[L, 1][2]
        a = x @ scaled_gate(L, 1).T
        if rank:
            _, _, Vt = torch.linalg.svd(x[fit] @ W, full_matrices=False)
            a = a + ((x @ W) @ Vt[:rank].T) @ Vt[:rank]
        out, c = torch.empty_like(a), torch.zeros(E, device=DEV)
        for r in index:
            out[r] = a[r] + c
            c = c + 0.3 * ((true[r] - a[r]).mean(0) - c)
        top = score(out[test_rows], T).topk(K).indices
        rt = torch.from_numpy(routes[T].astype(np.int64)).to(DEV)[test_rows]
        by_layer.append((top[:, :, None] == rt[:, None, :]).any(-1).float().mean().item())
    results.append(dict(rank=rank, right=float(np.mean(by_layer)), megabytes=(5120 + E) * rank * 2 * (nL - 1) / 1e6, by_layer=by_layer))
    say("rank", rank, f"{results[-1]['megabytes']:.1f} MB in 16 bits -> share of the next layer's experts among the first six: {results[-1]['right']:.4f}")
    json.dump(results, open(OUT, "w"), indent=1)

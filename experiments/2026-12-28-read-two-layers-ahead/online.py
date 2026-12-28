"""usage: online.py RECORDING.pkl CLIENT.json MODEL_DIR OUT.json    Can the correction that guess.py fits offline (c) be learned while serving?

Guesser b corrects each expert's guessed logit by a moving average of its error. Here the guessing matrix itself learns:
after every step it moves by RATE * error x state / |state|^2 (normalised least mean squares), averaged over the step's
rows; prompt rows, which the engine routes anyway, teach it the same way in batches. Nothing is fitted beforehand. Reported
on the same held-back prompts as guess.py, for the next layer. Needs torch and a GPU; the engine must be stopped.
"""
import json, sys
import numpy as np
import torch

OUT = sys.argv[4]
sys.argv = [sys.argv[0], *sys.argv[1:4], "/tmp"]
source = open(__file__.replace("online.py", "guess.py")).read().split("# --- c: ridge")[0]
exec(compile(source, "guess.py", "exec"))  # the routers, the recording and its checks

test_rows = torch.from_numpy(np.flatnonzero(row_test)).to(DEV)
index = [torch.from_numpy(r).to(DEV) for r in step_rows]
asked_of = [s["q"] for s in steps]
by_q = {}  # prompt chunks by request, for layer l
for l in range(nL):
    for rows_at, state_bits, n, q in prompts[main[l]]:
        by_q.setdefault((l, q), []).append((rows_at, state_bits, n))


def teach(W, c, x, err, rate, batch):
    """One update from ``x`` [n, 5120] and ``err`` [n, 384]: the mean over the rows, or batches of them."""
    for a in range(0, len(x), batch):
        xs, e = x[a : a + batch], err(slice(a, a + batch))
        g = xs @ xs.T; g.diagonal().add_(g.diagonal().mean() * 0.3 + 1e-6)  # the rows of a step are alike: solve for them together
        W += rate * (xs.T @ torch.linalg.solve(g, e))


results = []
for rate, use_prompts, batch in ((0.0, False, 1), (0.02, False, 64), (0.05, False, 64), (0.1, False, 64), (0.2, False, 64), (0.05, True, 64), (0.1, True, 64), (0.1, True, 256), (0.2, True, 256)):
    hits = 0.0
    for L in range(nL - 1):
        T = L + 1; x = bf(state[L]); true = bf(state[T]) @ gate[T].T; sw = scaled_gate(L, 1).T
        W, c = torch.zeros((5120, E), device=DEV), torch.zeros(E, device=DEV); out = torch.empty_like(true); seen = None
        for i, r in enumerate(index):
            q = asked_of[i]
            if q != seen:
                seen = q
                if use_prompts and rate:
                    for (ra, sa, na), (rb, sb, nb) in zip(by_q.get((L, q), []), by_q.get((T, q), [])):
                        if na == nb and np.array_equal(ra, rb):
                            px = bf(sa); pt = bf(sb) @ gate[T].T; pa = px @ sw
                            teach(W, c, px, lambda s: pt[s] - pa[s] - px[s] @ W - c, rate, batch)
            xr = x[r]; g = xr @ sw + xr @ W; out[r] = g + c
            c = c + 0.3 * ((true[r] - g).mean(0) - c)
            if rate:
                teach(W, c, xr, lambda s: true[r][s] - g[s] - c, rate, batch)
        top = score(out[test_rows], T).topk(K).indices
        rt = torch.from_numpy(routes[T].astype(np.int64)).to(DEV)[test_rows]
        hits += (top[:, :, None] == rt[:, None, :]).any(-1).float().mean().item()
    results.append(dict(rate=rate, prompts=use_prompts, batch=batch, right=hits / (nL - 1)))
    say("rate", rate, "prompt rows" if use_prompts else "decode rows only", batch, "-> share of the next layer's experts among the first six:", round(hits / (nL - 1), 4))
    json.dump(results, open(OUT, "w"), indent=1)

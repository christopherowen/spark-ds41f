"""usage: right.py OUT.npz    The chance that a draft is right, given that all before it are. FITTED OFFLINE, three folds by prompt: every number is for prompts the fit has not seen.
Before the step: the engine's confidence alone, with the drafter's and the model's certainty, with their hidden states.
What a layer shows during the step is in seen.py.
"""
from drafts import *
every = ("producer", "own", "target", "token", "before")
for which, rank, drop, decay in ((every, 64, .3, .1), (("producer",), 64, .3, .1), (("producer", "own"), 64, .3, .1), (("producer", "own", "target"), 64, .3, .1), (every, 128, .5, .3), (every, 32, .5, 1.0)):
    s = keep("net " + "+".join(which) + f" {rank} {drop}", net_fit(out["numbers"], which, rank, drop, decay)); report(f"net on {'+'.join(which)}, rank {rank}, dropout {drop}", s, f"{(len(which) * W * rank + rank * 64) * 2 / 2**20:.1f} MiB")
say("written")

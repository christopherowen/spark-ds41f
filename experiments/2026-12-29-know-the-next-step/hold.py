"""usage: hold.py ROWS.pkl|MIX.pkl...    Own uses beside the rule that the experts of a layer's last step stay (HELD=1; HELD=0 is without it): experts read by the recorded boots with their rows as they were, so no rule for drafts is in it. WINDOW=2 for both.
Prints a group's experts read before the first token and in its answers, and how many of its steps had 26 to 32 rows."""
from other import *
RULES = {"today": {}, "own uses": dict(own=True, ramp=192)}
if __name__ == "__main__":
    with get_context("fork").Pool(4) as w: got = dict(w.imap_unordered(job, [(n, run, slots, r) for run in sys.argv[1:] for slots in (5869, 10240) for n, r in RULES.items()]))
    for run in sys.argv[1:]:
        G = pickle.load(open(run, "rb")); name = np.array([g["name"] for g in G]); wide = np.array([[sum(26 <= (st["ids"][20][:, 0] >= 0).sum() <= 32 for st in g["steps"][1:] if 20 in st["ids"] and st["ids"][20].ndim == 2), len(g["steps"]) - 1, sum((st["ids"][20][:, 0] >= 0).sum() for st in g["steps"][1:] if 20 in st["ids"] and st["ids"][20].ndim == 2 and len(st["ids"][20]) <= 64)] for g in G], float)
        for slots in (5869, 10240):
            for n in RULES: print(f"{run.split('/')[-2]} {slots} slots, held {HELD}, {n:9s} " + " | ".join(f"{t} {got[n, run, slots][name == t, 0].mean():.0f} / {got[n, run, slots][name == t, 1].mean():.0f}" for t in dict.fromkeys(name)), f"| all {got[n, run, slots][:, :2].sum():.0f}", flush=True)
        print("steps with 26 to 32 rows, steps, rows a step: " + " | ".join(f"{t} {wide[name == t, 0].sum():.0f} of {wide[name == t, 1].sum():.0f}, {wide[name == t, 2].sum() / wide[name == t, 1].sum():.1f}" for t in dict.fromkeys(name)), flush=True)

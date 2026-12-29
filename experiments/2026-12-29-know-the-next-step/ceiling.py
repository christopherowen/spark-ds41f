"""usage: ceiling.py    What it saves if every wrong row stopped after layer 10, 20 or 30, with the engine's own confidence before the step. Each rule at its own best cut, chosen on fold 0, judged on folds 1 and 2."""
from walk import *
if __name__ == "__main__":
    c = conf_chance(); truth = np.where(right, 9.0, -9.0); cuts = (.05, .1, .15, .2, .25, .3, .35, .4, .5)
    pol = {f"cut {x}": Policy(c, x) for x in cuts} | {f"wrong rows stop after layer {l}, cut {x}": Policy(c, x, most=7 if x < .2 else 5, stops=((l, truth, .5),)) for l in (0, 5, 10, 15, 20, 25, 30, 35) for x in cuts} | {"only right drafts": Policy(truth, .5, most=7)}
    # the two parts of what a stopped row saves
    t = compare(pol, "cut 0.3")
    pick = lambda head: max((n for n in pol if n.startswith(head)), key=lambda n: t[n][3])
    b = pick("cut"); print("base, chosen on fold 0:", b, t[b].round(2))
    for l in (0, 5, 10, 15, 20, 25, 30, 35):
        n = pick(f"wrong rows stop after layer {l},"); g = lambda i: 100 * ((1 + t[n][i] / 100) / (1 + t[b][i] / 100) - 1); print(f"{n}: folds 1 and 2 {(g(4) + g(5)) / 2:+.1f}%, prose {g(1):+.1f}, code {g(2):+.1f}")

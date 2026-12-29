"""ring_compare.py OUT [BASE [ARM ...]]   The boots of ring.sh, OUT/ARM-N: every boot's value, and whether all boots of an arm lie on one side of all boots of the base (default: base against the rest).
ring_compare.py pairs DIR DIR [DIR DIR ...]   Boots of the same build, two by two: by how much they differ in each group. DIR holds grid.json, c1.json, c4.json, prefill.json, those that there are.

The grid's step is `step_ms_floor`, the mean without the slow outliers, and its groups go by rows. A group's difference between two boots is the mean over its shapes."""
import json, os, sys

GROUPS = ((2, 6), (8, 16), (24, 48), (72, 96))


def load(folder):
    """{group: {name: value}}, smaller is better everywhere."""
    found, got = {}, lambda name: json.load(open(os.path.join(folder, name))) if os.path.exists(os.path.join(folder, name)) else None
    if grid := got("grid.json"):
        for r in grid["engine"]:
            rows = r["shape"]["num_tokens"]  # of all requests together
            for low, high in GROUPS:
                if low <= rows <= high and r["shape"]["kind"] == "decode":
                    found.setdefault(f"grid, {low} to {high} rows, ms", {})[r["label"]] = r["step_ms_floor"]["mean"]
    for name, text in (("c1", "one request"), ("c4", "four requests"), ("c8", "eight requests"), ("c16", "16 requests")):
        if run := got(name + ".json"):
            found[f"decode, {text}, ms a token"] = {name: 1000 / run["summary"]["output_tps"]["mean"]}
            found[f"decode, {text}, ms a step"] = {name: 1000 / run["summary"]["server"]["steps_per_s"]["mean"]}
    if prefill := got("prefill.json"):
        for r in prefill["prefill"]:
            found[f"prefill, {r['size'] // 1024}K, ms for 1,000"] = {"prefill": 1e6 / r["tps"]["mean"]}
    return found


def change(a, b):
    """b against a in per cent, the mean over the shapes that both have"""
    names = [n for n in a if n in b]
    return 100 * sum(b[n] / a[n] - 1 for n in names) / len(names)


if __name__ == "__main__":
    if sys.argv[1] == "pairs":
        table = {}
        for one, two in zip(sys.argv[2::2], sys.argv[3::2]):
            a, b = load(one), load(two)
            for group in a:
                if group in b:
                    table.setdefault(group, []).append(change(a[group], b[group]))
        for group, all_of_it in table.items():
            print(f"{group:32} largest {max(map(abs, all_of_it)):.2f}%   " + " ".join(f"{v:+.2f}" for v in all_of_it))
        sys.exit()
    out, boots = sys.argv[1], {}
    for name in sorted(os.listdir(out)):
        if os.path.exists(os.path.join(out, name, "suite")):
            boots.setdefault(name.rsplit("-", 1)[0], {})[name] = load(os.path.join(out, name, "suite"))
    base = sys.argv[2] if len(sys.argv) > 2 else "base"
    for arm in sys.argv[3:] or [a for a in boots if a != base]:
        print(f"\n{arm} against {base}, change in per cent, less is faster")
        for group in next(iter(boots[base].values())):
            mean = {n: sum(b[group][n] for b in boots[base].values()) / len(boots[base]) for n in next(iter(boots[base].values()))[group]}
            own, new = ([change(mean, b[group]) for b in boots[side].values() if group in b] for side in (base, arm))
            verdict = "faster" if max(new) < min(own) else "SLOWER" if min(new) > max(own) else "level"
            print(f"  {group:32} {verdict:7} {sum(new) / len(new):+6.2f}   {arm} " + " ".join(f"{v:+.2f}" for v in new) + f"   {base} " + " ".join(f"{v:+.2f}" for v in own))

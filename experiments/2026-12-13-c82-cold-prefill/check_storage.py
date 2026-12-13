"""Audit paired 128-column slabs and the two BF16 workspace layouts."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
FIRST = "4ef9a9a6aa5ccf4099a49198c4f1cff5326f9729"
ROUTES = "bfd7998b80acf2373f7f248cf4724e78e1fb103c"
FINAL = "fa38a5a47b6fae1378fa93b41bf220097997401e"
MIB = 1024**2


def check_run(run, rev, graph, arms, gate=False):
    meta = run["meta"]
    assert meta["rev"] == rev and meta["temp"] < 55 and meta["graph"] == graph
    assert meta["exit"] == "exit 0" and meta["status"] == "SUCCESS"
    assert meta["script"] == ("pairbench" if gate else "unpad")
    sizes = [2000, 2048, 1536, 2560, 3072] if gate else [8192, 13810, 15607, 16192, 16384]
    masks = [1999, 2559] if gate else [8193, 16191]
    cases = [(n, a, s, False) for n in sizes for a in (96 if gate else 72, 384) for s in (False, True)]
    cases += [(n, 96, True, True) for n in masks]
    for name in (("gate", "record") if gate else ("record",)):
        assert len(run[name]) == len(cases) == 22
        for r, case in zip(run[name], cases, strict=True):
            assert (r["rows"], r["active"], r["skew"], r["mask"]) == case
            assert r["graph"] == graph and r["exact"]
            assert set(r["us"]) == set(r["med"]) == arms
            for k, times in r["us"].items():
                assert len(times) == 10 and min(times) > 0
                assert round(median(times), 2) == r["med"][k]
            if name == "gate":
                assert 0 < r["narrow"] < r["experts"] <= r["active"]
                assert 0 < r["live"] <= r["rows"] * 6
            else:
                assert set(r["scratch"]) == arms
                if gate:
                    assert len(set(r["scratch"].values())) == 1
                else:
                    s, m = r["scratch"], r["measured"]
                    assert set(m) == arms
                    assert all(s[k] <= m[k] < s[k] + MIB for k in arms)
                    assert s["tall"] > s["base"] > s["direct"] == s["packed"]
                    n = 6 * r["rows"]
                    padding = ((n+127)//128 + 384)*128 - n
                    assert s["tall"] - s["direct"] == padding * 5120 * 2
                    assert m["tall"] - m["direct"] >= 480*MIB
    if gate:
        assert [x["rows"] for x in run["alloc"]] == [2000, 2048, 2560]
        for x in run["alloc"]:
            assert set(x["bytes"]) == arms and len(set(x["bytes"].values())) == 1
    else:
        assert not run["gate"] and not run["alloc"]


def report(rows, ref):
    for k in rows[0]["med"]:
        if k != ref:
            changes = [100*(r["med"][k]/r["med"][ref]-1) for r in rows]
            print(k, "vs", ref, round(median(changes), 3), "faster", sum(x<0 for x in changes), "/", len(rows))


def main():
    g = json.loads((ROOT / "gate_runs.json").read_text())
    w = json.loads((ROOT / "layout_runs.json").read_text())
    assert set(g) == {"pg1", "pg3", "pg5", "pg6"} and set(w) == {"up1", "up2"}
    for k, rev in (("pg1", FIRST), ("pg3", ROUTES)):
        assert g[k]["meta"]["rev"] == rev and g[k]["meta"]["exit"] == "exit 1"
        assert not g[k]["record"] and not g[k]["gate"]
        assert "AssertionError" in g[k]["meta"]["status"]
    for i, graph in enumerate((False, True)):
        gate, out = g[f"pg{5+i}"], w[f"up{1+i}"]
        check_run(gate, FINAL, graph, {"base", "two", "split", "pair", "pair128"}, True)
        check_run(out, FIRST, graph, {"base", "tall", "direct", "packed"})
        for part in ("gate", "record"):
            for active in (96, 384):
                print("graph", graph, part, active)
                report([r for r in gate[part] if r["active"] == active], "base")
        print("graph", graph, "output layouts")
        for ref in ("tall", "base"):
            report(out["record"], ref)
        print("peak bytes at 16384", next(r["measured"] for r in out["record"] if r["rows"]==16384))
    print("Both failed attempts, 44 gate and 88 routed cases accounted for")


if __name__ == "__main__":
    main()

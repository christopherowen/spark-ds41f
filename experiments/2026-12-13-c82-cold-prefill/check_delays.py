"""Audit the exposed exchange intervals for equal-input-prefix diagnostic calls."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
REV = "55cd00992690cb066fedd06d68629387cc6a3cff"
LENGTHS = (2000, 2048, 2048, 2000, 2000, 2048)


def measures(enc, dec, request):
    assert enc["first"] == 0 and dec["first"] == 20
    assert enc["rows"] == dec["rows"] == request["prompt"]

    def rank_mean(row):
        for clock in ("gpu_ms", "host_ms"):
            for timings in row[clock].values():
                assert len(timings) == 4 and min(timings) >= 0
        return {k: mean(v) for k, v in row["gpu_ms"].items()}

    e, d = rank_mean(enc), rank_mean(dec)
    assert ("wo_join" in d) == (request["prompt"] == 2048)
    local = d["wo_local"] + d["wo"]
    direct, split = d["wo_direct"], d.get("wo_join", 0)
    bands = e["moe_band_join"] + d["moe_band_join"]
    expert = bands + d["moe_join"]
    wo = direct + split + e["wo_encoder_join"]
    stages = ("down", "gate", "combine", "moe_local", "moe_band_local", "moe_join", "moe_band_join")
    projection = sum(e.get(x, 0) + d.get(x, 0) for x in stages)
    return dict(model=sum(e.values())+sum(d.values()),
                ttft=request["mean_ms"]["time_to_first_token_seconds"],
                encoder_join=e["wo_encoder_join"], direct=direct, split_join=split,
                decoder_remainder=local, decoder_wo=local+direct+split,
                band_join=bands, other_join=d["moe_join"],
                exposed=wo+expert, expert_chain=projection)


def main():
    raw = json.loads((ROOT / "delay_runs.json").read_text())
    reference = json.loads((ROOT / "joint_service.json").read_text())["joint"]["range"][0]
    scores = {p["n"]: p["score"] for p in reference["requests"]}
    assert len({b["started"] for b in raw}) == len(raw) == 2
    for b in raw:
        assert b["rev"] == REV and Path(b["profile"]).stem == "waits"
        assert not b["disc"] and not any(b["thermal_ms"])
        assert len(b["memory"]) == 4 and not any(x["swap_growth_gib"] for x in b["memory"])
        assert len(b["samples"]) == 3 and all(ok for n, s, ok in b["samples"])
        assert b["boundary"][0]["seed_digest"] == reference["seed_digest"]
        assert [x["prompt"] for x in b["boundary"][1:]] == [2560, 2048, *LENGTHS]
        sizes = [n for n, t, ok in b["samples"]] + [2560, 2048, *LENGTHS]
        assert [x["rows"] for x in b["trace"]] == [n for n in sizes for _ in range(2)]
        for p in b["boundary"][1:]:
            assert p["variants"] == p["count"] == 1
            assert p["score"] == scores.setdefault(p["prompt"], p["score"])
        print(b["started"], b["samples"], b["fail"])
        for n in (2000, 2048):
            out = []
            for i, size in enumerate(LENGTHS, start=5):
                if size == n:
                    out.append(measures(*b["trace"][2*i:2*i+2], b["boundary"][i-2]))
            assert len(out) == 3
            print(n, {k: round(mean(s[k] for s in out), 3) for k in out[0]})


if __name__ == "__main__":
    main()

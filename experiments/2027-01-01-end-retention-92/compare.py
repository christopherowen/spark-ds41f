"""Check the two boots per arm against the intended histories and summarize the results."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RUNS = ("control1", "large1", "large2", "control2", "fixed1", "fixed2")
GROUPS = ("turn", "last", "other", "repeat")


def summarize(reports):
    base = reports["control1"]
    for name in RUNS:
        run = reports[name]
        assert run["prompt_digest"] == base["prompt_digest"]
        assert all(run["identity"][key] == base["identity"][key]
                   for key in ("fresh", "keep", "immediate-seed", "timing-seed",
                               "between", "between-again"))
        assert len(run["rows"]) == 32
    for arm in ("control", "large", "fixed"):
        a, b = [reports[arm + n] for n in ("1", "2")]
        assert a["identity"]["aged"] == b["identity"]["aged"]
        assert a["identity"]["immediate"] == b["identity"]["immediate"]
    summary = {}
    for name in RUNS:
        run = reports[name]
        result = {}
        for group in GROUPS:
            rows = [r for r in run["rows"] if r["name"].split("-")[0] == group]
            expected = "immediate" if group == "turn" else "fresh"
            anchors = {r["name"]: r["responses"][expected] for r in base["rows"]}
            assert len(rows) == 8
            result[group] = dict(
                mean_first_ms=round(1000 * mean(r["ttft"] for r in rows), 3),
                changed_answers_vs_fresh=sum(r["cold"]["first_token_change"] is not None
                                             for r in rows),
                changed_first_chosen_score_vs_fresh=sum(
                    r["cold"]["first_reported_scores"][0] != r["cold"]["first_reported_scores"][1]
                    for r in rows
                ),
                changed_scores_or_ids_vs_target={
                    when: sum(r["responses"][when] != anchors[r["name"]] for r in rows)
                    for when in ("immediate", "aged")
                },
                matching_timing_cache_depth=sum(
                    r["cached"]["aged"] == r["cached"]["timing"] for r in rows
                ),
                max_common_prefix_score_delta=max(r["cold"]["max_score_delta"] for r in rows),
            )
        summary[name] = result
    return summary


if __name__ == "__main__":
    reports = {n: json.loads((ROOT / "startup" / n / "report.json").read_text()) for n in RUNS}
    print(json.dumps(summarize(reports), indent=2))

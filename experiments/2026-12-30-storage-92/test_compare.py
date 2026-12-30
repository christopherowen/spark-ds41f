"""Offline checks for the four-boot reducer. Run on a lab host."""
import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from compare import reduce_runs  # noqa: E402


def quartet(order):
    runs = []
    for i, label in enumerate(order):
        rows = [dict(group=g, tokens=17, sha="a"*64, first=1,
                     last=11 if label == "A" else 9, draft=[3, 5, 2])
                for g in ("warm", "one-prose", "one-code")]
        runs.append(dict(host="test", model="m", image="i", pin="p", profile="x",
                         package=label, revision=label, container=str(i), boot=i, rows=rows))
    return runs


@pytest.mark.parametrize("order", ["ABBA", "BAAB"])
def test_pair_order_and_failures(order):
    data = quartet(order)
    out = reduce_runs(data, order)
    assert out["groups"]["all"]["gain_pct"] == [25.0, 25.0]
    assert out["groups"]["one-prose"]["half95_pp"] == 0
    data[2]["rows"][1]["draft"][0] += 1
    data[3]["rows"][2]["sha"] = "b"*64
    out = reduce_runs(data, order)
    assert out["draft_change"] == [2] and out["answer_mismatch"] == [3]
    for key in ("container", "profile", "boot", "host", "package", "revision"):
        changed = copy.deepcopy(data)
        changed[0][key] = ("different" if key in ("profile", "host") else data[1][key])
        with pytest.raises(ValueError):
            reduce_runs(changed, order)

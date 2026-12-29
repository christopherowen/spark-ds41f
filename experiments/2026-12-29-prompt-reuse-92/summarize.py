"""Summarize private engine logs without exporting expert identities or request content."""

import json
import sys
from pathlib import Path


def diff(a, b):
    counters = {k: b["counters"][k] - v for k, v in a["counters"].items()}
    assert counters["total_bytes_read"] >= counters["bg_bytes_read"] >= 0
    return dict(
        seconds=(b["ns"] - a["ns"]) / 1e9,
        read_GB=counters["total_bytes_read"] / 1e9,
        background_GB=counters["bg_bytes_read"] / 1e9,
        wait_w13_s=counters["w13_wait_ns"] / 1e9,
        wait_w2_s=counters["w2_wait_ns"] / 1e9,
        abandoned=counters["bg_aborted_partial"],
        cancelled=counters["bg_cancelled_unstarted"],
        hits=counters["hits"],
        misses=counters["misses"],
        ahead=b["ahead"] - a["ahead"],
        mapped=a["mapped"],
        lent=a["lent"],
    )


def unpack(masks):
    return int.from_bytes(b"".join(bytes.fromhex(m) for m in masks), "little")


def document(events):
    chunks = [e for e in events if e["prompt"]]
    decode = {e["decode"]: e for e in events if not e["prompt"]}
    assert events[:len(chunks)] == chunks and 1 in decode
    assert chunks[0]["start"] == 0 and not chunks[-1]["layers"]
    assert all(c["layers"] == len(c["resident"]) for c in chunks[:-1])
    stride = chunks[0]["stride"]
    assert stride > 0 and all(c["stride"] == stride for c in chunks)
    unique = []
    resident = []
    passes = []
    for step, end in zip(chunks, events[1:len(chunks) + 1], strict=True):
        routes = end["previous"]
        assert len(routes) == len(step["resident"]) == 20
        masks = [routes[str(i)] for i in range(len(routes))]
        assert all(rows == step["rows"] for rows, _ in masks)
        assert all(len(bits) == len(before) for (_, bits), before in zip(masks, step["resident"]))
        unique.append(unpack([bits for _, bits in masks]))
        resident.append(unpack(step["resident"]))
        passes.append(dict(
            start=step["start"], rows=step["rows"], planned=step["layers"],
            distinct=unique[-1].bit_count(),
            present=(unique[-1] & resident[-1]).bit_count(),
            **diff(step, end),
        ))
    groups = {}
    for count in range(2, len(chunks)):
        union = 0
        for keys in unique[:count]:
            union |= keys
        floor = (union & ~resident[0]).bit_count()
        measured = diff(chunks[0], chunks[count])
        groups[str(count)] = dict(
            distinct=union.bit_count(),
            repeated=sum(k.bit_count() for k in unique[:count]) - union.bit_count(),
            initially_missing=floor,
            minimum_GB=floor * stride / 1e9,
            maximum_saving_GB=measured["read_GB"] - floor * stride / 1e9,
            also_in_tail=(union & unique[-1]).bit_count(),
            **measured,
        )
    phases = {}
    for start, stop in ((1, 9), (9, 25), (25, 49), (49, max(decode))):
        if start in decode and stop > start and stop in decode:
            phases[str(start)] = dict(steps=stop - start, **diff(decode[start], decode[stop]))
    return dict(stride=stride, passes=passes, groups=groups, decode_windows=phases,
                total=diff(chunks[0], decode[1]))


def extract(path):
    docs = []
    for line in path.read_text(errors="replace").splitlines():
        if "PROMPT_REUSE {" not in line:
            continue
        row, _ = json.JSONDecoder().raw_decode(line.split("PROMPT_REUSE ", 1)[1])
        if row["prompt"] and not row["start"]:
            docs.append([])
        if docs:
            docs[-1].append(row)
    result = [document(d) for d in docs if d[0]["rows"] >= 1024]
    assert len(result) == 6 and len(result[-1]["passes"]) > 1
    return result


if __name__ == "__main__":
    print(json.dumps({Path(p).parent.name: extract(Path(p)) for p in sys.argv[1:]}, indent=2))

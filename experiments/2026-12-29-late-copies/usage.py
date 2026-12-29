#!/usr/bin/env python3
"""How many of a layer's 384 experts some rows use: usage.py text-routes.npz   (standard library only)

text-routes.npz is on exp/2026-12-28-kernel-limits-next (experiments/2026-12-28-kernel-limits-next/tools): the routes of 26 recorded answers of 255 tokens,
prose and code prompts in turn, [layers, rows, 6] each. Rows of several answers are put together. One code answer is missing in the middle: the answers' routes
are alike within prose and within code (cosine 0.31) and not across (0.09), which gives the order below."""
import array, ast, re, sys, zipfile

ORDER = "PCPCPCPCPCPCPCPPCPCPCPCPCP"
z = zipfile.ZipFile(sys.argv[1])
texts = []
for name in sorted(z.namelist(), key=lambda n: int(re.search(r"\d+", n)[0])):
    b = z.read(name)
    h = int.from_bytes(b[8:10], "little")
    head = ast.literal_eval(b[10:10 + h].decode())
    assert head["descr"] == "<i2" and not head["fortran_order"]
    a = array.array("h")
    a.frombytes(b[10 + h:])
    texts.append((head["shape"], a))
assert len(texts) == len(ORDER)
for kind, some in (("mixed", texts), ("prose", [t for t, k in zip(texts, ORDER) if k == "P"]), ("code", [t for t, k in zip(texts, ORDER) if k == "C"])):
    total = sum(shape[1] for shape, _ in some)
    for rows in (2040, 4000, total):
        if rows > total or rows == 4000 == total:
            continue
        used = []
        for layer in range(40):
            seen, left = set(), rows
            for (_, r, k), a in some:
                take = min(r, left)
                seen.update(a[layer * r * k: layer * r * k + take * k])
                left -= take
            used.append(len(seen - {-1}))
        for name, part in (("0-19", used[:20]), ("20-39", used[20:])):
            print(f"{kind:5} {rows:5d} rows, layers {name:5}: mean {sum(part) / 20:5.1f} ({sum(part) / 76.8:4.1f}%), smallest {min(part)}, largest {max(part)}")

"""Count RIPAL word-corruption flags per run card, every flag of each footnote."""
import re, sys
for f in sys.argv[1:]:
    out, n = [], 0
    for line in open(f):
        m = re.search(r"C=(\d) major word corruption — (.*)", line)
        if m:
            ids = re.findall(r"L\d/T\d+", m.group(2))
            n += len(ids)
            out.append(f"C{m.group(1)}:" + ",".join(ids))
    print(f"{f:52s} {n} {' '.join(out)}")

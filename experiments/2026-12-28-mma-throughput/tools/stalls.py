"""usage: stalls.py BASE   Issue cycles the compiler scheduled in both builds of a kernel, block by block (BASE-without/-with .cubin and .asm).

The top 23 bits of a 128-bit instruction hold its schedule: stall cycles (bits 105-108), barriers it sets, and barriers it waits for
(bits 116-121). The sum of the stalls is the least time one warp needs for a stretch of code; waits for memory and for the shared
matrix-multiply unit come on top. Stretches are split at synchronisation barriers."""
import re, sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mma_pairs import text_sections

for arm in ("without", "with"):
    code = b"".join(text_sections(open(f"{sys.argv[1]}-{arm}.cubin", "rb").read()).values())
    names = [re.sub(r"^@!?U?P\w+\s+", "", m[1]).split()[0].rstrip(";") for m in re.finditer(r"^\s+/\*[0-9a-f]+\*/\s+(.*)", open(f"{sys.argv[1]}-{arm}.asm").read(), re.M)]
    words = [int.from_bytes(code[i:i + 16], "little") for i in range(0, len(code), 16)]
    stretch, rows = [0, 0, 0, 0], []
    for name, word in zip(names, words):
        stretch[0] += 1
        stretch[1] += word >> 105 & 15
        stretch[2] += bool(word >> 116 & 63)
        stretch[3] += "MMA" in name
        if name.startswith(("BAR", "EXIT")):
            rows.append(tuple(stretch))
            stretch = [0, 0, 0, 0]
    print(f"{arm}: {len(words)} instructions, {sum(w >> 105 & 15 for w in words)} stall cycles, {sum(bool(w >> 116 & 63) for w in words)} waits")
    print("  stretch: instructions/stall cycles/waits/matrix multiplies: " + " ".join("/".join(map(str, r)) for r in rows))

"""one_packed.py PREPARED_LINK EXPERT OUT   Takes one expert out of a packed file: tables, the bytes of each piece, the pieces; and the plain tiles."""
import json, struct, sys
path, e, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
with open(path + ".packed", "rb") as f, open(path, "rb") as p, open(out, "wb") as o:
    head = f.read(4096); info = json.loads(head[16 : 16 + struct.unpack_from("<I", head, 12)[0]]); f.seek(4096); tables = f.read(32768); at = struct.unpack(f"<{info['num_experts'] * info['parts'] + 1}I", f.read(4 * (info["num_experts"] * info["parts"] + 1)))
    n = info["parts"]; a = at[e * n : (e + 1) * n + 1]; w13 = 12; stride = info["plain_bytes"] // info["num_experts"]; parts = [i for i in range(n) if i not in (w13, n - 1)]
    o.write(struct.pack("<I", len(parts)) + tables); plain = [1 << 20] * 11 + [262144] + [1 << 20] * 5 + [655360]; assert len(parts) == len(plain)
    meta13 = (a[w13 + 1] - a[w13]) * 4096; at_plain = []; pos = 0
    for i in range(18): at_plain.append(pos + (meta13 if i >= 12 else 0)); pos += plain[i]
    for i, q, size in zip(parts, at_plain, plain):
        f.seek(a[i] * 4096); body = f.read((a[i + 1] - a[i]) * 4096); p.seek(4096 + e * stride + q); o.write(struct.pack("<II", len(body), size) + body + p.read(size))

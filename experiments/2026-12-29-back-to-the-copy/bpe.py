"""The model's tokenizer without its library: byte-level BPE, as tokenizer.json says. Letters, digits and signs by Unicode category."""
import json, re, sys, unicodedata
class Tokenizer:
    def __init__(s, path):
        t = json.load(open(path)); s.vocab = t["model"]["vocab"]; s.rank = {tuple(m.split(" ")) if isinstance(m, str) else tuple(m): i for i, m in enumerate(t["model"]["merges"])}
        chars = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); rest = [c for c in range(256) if c not in chars]
        s.byte = {c: chr(c) for c in chars} | {c: chr(256 + i) for i, c in enumerate(rest)}; s.back = {v: k for k, v in s.byte.items()}; s.name = {i: k for k, i in s.vocab.items()}; s.known = {}
        cats = {};
        for c in range(0x3000): cats.setdefault(unicodedata.category(chr(c))[0], []).append(c)
        cls = lambda *k: "".join(re.escape(chr(c)) for x in k for c in cats.get(x, ()))
        L, M, P, S, N = (cls(x) for x in "LMPSN"); q = re.escape("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
        s.digits = re.compile(f"[{N}]{{1,3}}"); s.split = re.compile(f"[{q}][A-Za-z]+|[^\r\n{L}{P}{S}]?[{L}{M}]+| ?[{P}{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+")
    def pieces(s, text):
        def isolated(rx, x):
            at = 0
            for m in rx.finditer(x):
                if m.start() > at: yield x[at:m.start()], False
                yield m.group(), True; at = m.end()
            if at < len(x): yield x[at:], False
        for a, digit in isolated(s.digits, text):
            if digit: yield a
            else: yield from (b for b, _ in isolated(s.split, a))
    def word(s, w):
        if w not in s.known:
            p = [s.byte[b] for b in w.encode()]
            while len(p) > 1:
                best = min(range(len(p) - 1), key=lambda i: s.rank.get((p[i], p[i + 1]), 1 << 30))
                if (p[best], p[best + 1]) not in s.rank: break
                a, b = p[best], p[best + 1]; out, i = [], 0
                while i < len(p):
                    if i < len(p) - 1 and p[i] == a and p[i + 1] == b: out.append(a + b); i += 2
                    else: out.append(p[i]); i += 1
                p = out
            s.known[w] = [s.vocab[x] for x in p]
        return s.known[w]
    def encode(s, text): return [i for w in s.pieces(text) for i in s.word(w)]
    def decode(s, ids): return bytes(b for i in ids for b in (s.back[c] for c in s.name[i])).decode("utf-8", "replace")

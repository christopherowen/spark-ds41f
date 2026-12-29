#!/usr/bin/env python3
"""full_chars.py TOKENIZER.json REPO   How many characters of the old READMEs give the prompt of nearly the full context: the count that
../2026-12-28-shared-kv-blocks/client.py makes with the server's /tokenize, made without the server. Runs in the engine's image."""
import glob, sys
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1]); ask = "Say in a few sentences what this text is about.\n\n"
source = "".join(open(p, errors="replace").read() for p in sorted(glob.glob(sys.argv[2] + "/experiments/2026-1[01]*/README.md"))) * 3
text = source[:3_400_000]
for _ in range(4):
    count = len(tok.encode(ask + text, add_special_tokens=False).ids)
    print(len(text), "characters,", count, "tokens", file=sys.stderr)
    if 1_046_700 <= count <= 1_047_000:
        break
    text = source[:int(len(text) * 1_046_900 / count)]
print(len(text))

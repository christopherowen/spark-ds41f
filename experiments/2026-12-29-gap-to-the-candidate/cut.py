"""usage: cut.py RAW.json TOKENIZER.json OUT.json   Cuts each long text to its number of tokens and puts the code word in at 55% of it, at a paragraph's end."""
import json, sys
from tokenizers import Tokenizer
raw, tok = json.load(open(sys.argv[1])), Tokenizer.from_file(sys.argv[2])
count = lambda t: len(tok.encode(t, add_special_tokens=False).ids)
for l in raw["long"] + raw["check"]:
    text = l.pop("text"); room = l["size"] - count(l["ask"]) - 40
    ids = tok.encode(text, add_special_tokens=False)
    assert len(ids.ids) >= room, (l["word"], len(ids.ids), room)
    text = text[:ids.offsets[room][0]]
    at = text.index("\n\n", int(len(text) * .55))
    l["prompt"] = f"{text[:at]}\n\nNote for the reader: the code word of this text is {l.pop('word')}.{text[at:]}{l['ask']}"
    l["tokens"] = count(l["prompt"]); l.pop("ask"); print(l["size"], l["tokens"], repr(l["prompt"][:50]))
json.dump(raw, open(sys.argv[3], "w"), indent=1)
print({k: [count(t) for t in raw[k]] for k in ("one_prose", "one_code")}, [count(r["original"]) for r in raw["rewrite"]], [[count(t) for t in c] for c in raw["chats"]])

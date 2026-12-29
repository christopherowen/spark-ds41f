"""usage: prompts.py TOKENIZER.json DOCS OUT.json CLIENT.py   CLIENT.py: 46cc49111f1:experiments/2026-12-28-memory-for-experts/client.py, for its lists.
The prompts of both arms for client.py, from this repository's own docs (DOCS at 917ff6c7bd0).
long: 128, 512, 1,000, 2,000 and 4,000 tokens of two texts, each prompt twice, the sizes in another order each time. Decoding with one and four requests is left to
memory-for-experts' client; here two of prose and two of code are asked at once. longer: 16,000 tokens of both texts, alone and at once. chats: a conversation of three turns, another one, and the first again; their later turns bring 30 to 1,000 new tokens."""
import ast, json, sys
from pathlib import Path
from tokenizers import Tokenizer
tok, docs = Tokenizer.from_file(sys.argv[1]), Path(sys.argv[2])
lists = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(Path(sys.argv[4]).read_text()).body
         if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("PROSE", "CODE", "WARM")}  # the lists of memory-for-experts' client
prose, code = lists["PROSE"][:4], lists["CODE"][:4]
count = lambda text: len(tok.encode(text, add_special_tokens=False).ids)
ask = "\n\n---\nIn two sentences, what is this text about?"


source = "".join(p.read_text() for p in sorted(docs.glob("*.md")))


def cut(start, size, end=ask):
    text = source[start:][:size * 8]
    ids = tok.encode(text, add_special_tokens=False)
    return text[:ids.offsets[size - count(end)][0]] + end


sizes, texts = (128, 512, 1000, 2000, 4000), (20_000, 220_000)
long, turn = [], 0
for _ in range(2):
    for start in texts:
        order = sizes[turn % 5:] + sizes[:turn % 5]; turn += 2
        long += [dict(size=s, prompt=cut(start, s), start=start) for s in order]
chat = [cut(60_000, 1500), "Here is a second text.\n\n" + cut(80_000, 500), "Which of the two is harder to follow, and why? Answer in about 100 words."]
other = ["What is the difference between a virus and a bacterium? Answer in about 150 words.", cut(160_000, 1000), cut(180_000, 250)]
out = dict(warm=lists["WARM"][:2], one_prose=[], one_code=[], four_prose=[], four_code=[], two_prose=prose[:2], two_code=code[:2], long=long, longer=[cut(start, 16_000) for start in (100_000, 260_000)],
           chats=[chat, other, chat], rewrite=[])
json.dump(out, open(sys.argv[3], "w"), indent=1)
print(len(long), "long prompts of", sorted({count(l["prompt"]) for l in long}), "tokens; turns of", [[count(t) for t in c] for c in out["chats"]])

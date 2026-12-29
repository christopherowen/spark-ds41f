"""usage: prompts.py TOKENIZER.json DOCS OUT.json CLIENT.py   CLIENT.py: 46cc49111f1:experiments/2026-12-28-memory-for-experts/client.py, for its lists.
The prompts of both arms for client.py, from this repository's own docs (DOCS at 917ff6c7bd0).
long: 128, 512, 1,000, 2,000 and 4,000 tokens of three texts, each prompt twice, the sizes in another order each time. one and four: four prompts of prose and of code, each
twice alone and three times together. chats: a conversation of three turns, another one, and the first again; their later turns bring 30 to 1,000 new tokens."""
import ast, json, sys
from pathlib import Path
from tokenizers import Tokenizer
tok, docs = Tokenizer.from_file(sys.argv[1]), Path(sys.argv[2])
lists = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(Path(sys.argv[4]).read_text()).body
         if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("PROSE", "CODE", "WARM")}  # the lists of memory-for-experts' client
prose, code = lists["PROSE"][:4], lists["CODE"][:4]
count = lambda text: len(tok.encode(text, add_special_tokens=False).ids)
ask = "\n\n---\nIn two sentences, what is this text about?"


def cut(name, start, size, end=ask):
    text = (docs / f"{name}.md").read_text()[start:]
    ids = tok.encode(text, add_special_tokens=False)
    return text[:ids.offsets[size - count(end)][0]] + end


sizes, texts = (128, 512, 1000, 2000, 4000), (("methodology", 0), ("setup", 2000), ("switchless-topology", 0))
long, turn = [], 0
for _ in range(2):
    for name, start in texts:
        order = sizes[turn % 5:] + sizes[:turn % 5]; turn += 2
        long += [dict(size=s, prompt=cut(name, start, s), text=name) for s in order]
chat = [cut("methodology", 20000, 1500), "Here is a second text.\n\n" + cut("setup", 30000, 500), "Which of the two is harder to follow, and why? Answer in about 100 words."]
other = ["What is the difference between a virus and a bacterium? Answer in about 150 words.", cut("setup", 40000, 1000), cut("methodology", 40000, 250)]
out = dict(warm=lists["WARM"], one_prose=prose * 2, one_code=code * 2, four_prose=[prose] * 2, four_code=[code] * 2, eight_prose=prose, eight_code=code, long=long,
           chats=[chat, other, chat], rewrite=[])
json.dump(out, open(sys.argv[3], "w"), indent=1)
print(len(long), "long prompts of", sorted({count(l["prompt"]) for l in long}), "tokens; turns of", [[count(t) for t in c] for c in out["chats"]])

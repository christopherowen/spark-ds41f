import json, sys, collections
sys.path.insert(0, "."); from bpe import Tokenizer
tok = Tokenizer("~/ds41-rattle/model-1214/tokenizer.json")
for src in sys.argv[1:]:
    n = collections.Counter()
    with open(src.replace(".jsonl", ".ids.jsonl"), "w") as f:
        for line in open(src):
            r = json.loads(line); ids, turns, kinds = [], [], []
            for text, kind in r["parts"]:
                new = tok.encode(text)
                if kind and new:
                    if turns and turns[-1][1] == len(ids): turns[-1][1] += len(new)
                    else: turns.append([len(ids), len(ids)+len(new)])
                    kinds.append([len(ids), len(ids)+len(new), kind]); n[kind] += len(new)
                ids += new
            f.write(json.dumps({"id": r["id"], "set": r["set"], "ids": ids, "turns": turns, "kinds": kinds})+"\n")
    print(src, dict(n))

"""usage: four.py texts FOUR.json                                        on the machine that ran the requests
       four.py ids TOKENIZER.json FOUR.json WORDS.json CODE PROSE > FOUR.ids.jsonl
The four rewriting requests of the side-by-side with their answers: a file and a text to repeat, and the same two with a word replaced. The file is this Python's bisect.py, the text a page of Perl's documentation, both from the machine that ran the requests (macOS 27); the answers are checked by the recorded sums.
CODE and PROSE are the levels of the modelled drafter: level,spread,fade."""
import json, sys
def texts():
    import re, hashlib, bisect, inspect, subprocess
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()[:12]
    source = inspect.getsource(bisect).split("# Overwrite above definitions")[0].rstrip()+"\n"
    prose=subprocess.run(["/usr/bin/pod2text","-u","-w","100000","/System/Library/Perl/5.34/pods/perlopentut.pod"],capture_output=True,text=True).stdout
    prose=prose[prose.index("DESCRIPTION"):][:3200].rsplit("\n\n",1)[0]
    rep={"file":"document","files":"documents","File":"Document","Files":"Documents"}; keep=(1,1,1,1,1,1,1,1,1,1,1,1,1,0,1,0,0,1,1,1); it=iter(keep)
    ep=re.sub(r"[Ff]iles?",lambda m: rep[m.group()] if next(it) else m.group(),prose)
    out=[dict(name="copy-prose",prompt=f"Repeat the following text word for word. Write nothing else.\n\n{prose}",answer=prose),
     dict(name="copy-code",prompt=f"Repeat the following file exactly, in one code block. Write nothing else.\n\n```python\n{source}```",answer="```python\n"+source+"```"),
     dict(name="edit-code",prompt="Rename the parameter `lo` to `start` and the parameter `hi` to `end` everywhere in this file, also in the comments and docstrings. "f"Return the whole file in one code block and write nothing else.\n\n```python\n{source}```",answer="```python\n"+re.sub(r"\bhi\b","end",re.sub(r"\blo\b","start",source))+"```"),
     dict(name="edit-prose",prompt="Return the following text with every occurrence of the word \"file\" replaced by \"document\" and \"files\" by \"documents\". Change nothing else and write nothing else.\n\n"+prose,answer=ep)]
    for o,w in zip(out,("221f21403d0b","c0b566bee663","f3a289235acf","3be004dfd222")): assert any(sha(o["answer"]+x)==w for x in ("","\n")),o["name"]

    json.dump(out, open(sys.argv[2], "w"))
def ids():
    from bpe import Tokenizer
    tok = Tokenizer(sys.argv[2]); words = []; level = dict(zip(("code", "prose"), ([float(v) for v in x.split(",")] for x in sys.argv[5:7])))
    for d in json.load(open(sys.argv[3])):
        P = [0, 1, 2]+tok.encode(d["prompt"])+[3]; A = tok.encode(d["answer"])+[1]; x = P+A; a = len(P); l, spread, fade = level[d["name"].split("-")[1]]     # four tokens stand for the template's
        words.append(dict(name=d["name"], words={str(i): tok.decode([i]) if i > 3 else "" for i in set(x)}))
        print(json.dumps(dict(id=d["name"], set="four", ids=x, turns=[[a, len(x)]], kinds=[[a, len(x), d["name"]]], level=l, model=dict(spread=spread, fade=fade, late=1., agree4=l, agree8=l, agree16=l, shared=.5, carry=.9))))
    json.dump(words, open(sys.argv[4], "w"))
{"texts": texts, "ids": ids}[sys.argv[1]]()

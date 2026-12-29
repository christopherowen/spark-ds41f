"""usage: make_prompts.py OUT.json   Runs on the Mac. The prompts, before the long ones are cut to their token counts (cut.py, on the node).
Long texts: the manual of Perl as plain text and this repository's docs at 917ff6c7bd0."""
import json, pathlib, subprocess, sys
HERE = pathlib.Path(__file__).parent; PODS = pathlib.Path("/System/Library/Perl/5.34/pods")
plain = lambda name: subprocess.run(["/usr/bin/pod2text", "-u", "-w", "100000", str(PODS / f"{name}.pod")], capture_output=True, text=True, check=True).stdout
git = lambda *a: subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True, check=True).stdout
def docs(names): return "\n\n".join(git("show", f"917ff6c7bd0:docs/{n}.md") for n in names)

short = json.load(open(HERE / "short-prompts.json")); PROSE, CODE, WARM = short["prose"], short["code"], short["warm"]

ASK = "\n\n---\nFirst give the code word that this text mentions. Then describe in your own words, in about 250 words, what the text explains."
manual = [plain(n) for n in ("perlipc", "perlfaq5", "perlthrtut", "perldebug", "perlport", "perlretut")]
big = "\n\n".join(plain(n) for n in ("perlop", "perlguts", "perlsub", "perlunicode", "perlfaq4", "perlvar", "perlhacktips"))
more = "\n\n".join(plain(n) for n in ("perlfunc", "perldiag", "perlre"))
ours = [docs([n]) for n in ("methodology", "setup")]
names = sorted(p.split("/")[-1][:-3] for p in git("ls-tree", "-r", "--full-tree", "--name-only", "917ff6c7bd0", "docs").split() if p.endswith(".md") and p.count("/") == 1)
ours_big = docs(n for n in names if n not in ("methodology", "setup"))
long = []
for size, texts in ((2000, [manual[0], ours[0], manual[1], ours[1]]), (8000, [manual[2], ours_big[20000:], manual[3]]),
                    (32000, [manual[4] + manual[5], ours_big[100000:], big[330000:]]), (120000, [big, more])):
    for i, text in enumerate(texts):
        long.append(dict(size=size, text=text[:size * 7], word=f"{['cobalt','amber','violet','copper'][i]}-{['heron','falcon','badger','otter'][i]}-{size // 1000 + 11 * i}", ask=ASK))

chats = [  # each conversation: the texts of its turns
    ["What is the difference between a virus and a bacterium? Answer in about 150 words.",
     "Give two examples of each, with one sentence on why they matter.", "Now explain it to a ten-year-old in about 120 words."],
    [plain("perlobj")[:34000] + "\n\n---\nWhich three points of this text matter most to a beginner? Answer in about 150 words.",
     "Explain the second point with a short example.", "What does the text leave out? Answer in about 120 words."],
    [plain("perlopentut") + "\n\n---\nSummarise this text in about 150 words.",
     "Here is a second text.\n\n" + plain("perldsc")[:6500] + "\n\n---\nHow does it relate to the first one? Answer in about 150 words.", "Which of the two is harder to understand, and why? Answer in about 100 words."]]

import bisect, inspect
source = inspect.getsource(bisect).split("# Overwrite above definitions")[0].rstrip() + "\n"
prose = plain("perlopentut")
prose = prose[prose.index("DESCRIPTION"):][:3200].rsplit("\n\n", 1)[0]
rewrite = [
    dict(name="copy-prose", original=prose, text=f"Repeat the following text word for word. Write nothing else.\n\n{prose}"),
    dict(name="copy-code", original=source, text=f"Repeat the following file exactly, in one code block. Write nothing else.\n\n```python\n{source}```"),
    dict(name="edit-code", original=source, text="Rename the parameter `lo` to `start` and the parameter `hi` to `end` everywhere in this file, also in the comments and docstrings. "
         f"Return the whole file in one code block and write nothing else.\n\n```python\n{source}```"),
    dict(name="edit-prose", original=prose, text="Return the following text with every occurrence of the word \"file\" replaced by \"document\" and \"files\" by \"documents\". Change nothing else and write nothing else.\n\n" + prose)]
check = [dict(size=4035, text=manual[4][:30000], word="silver-lynx-77", ask=ASK), dict(size=8000, text=manual[4][40000:96000], word="crimson-stork-52", ask="\n\n---\nGive the code word that this text mentions, and nothing else.")]
out = dict(check=check, warm=WARM, one_prose=PROSE[:8], one_code=CODE[:8], four_prose=[PROSE[8:12], PROSE[12:16]], four_code=[CODE[8:12], CODE[12:16]],
           eight_prose=PROSE[16:24], eight_code=CODE[16:24], long=long, chats=chats, rewrite=rewrite)
json.dump(out, open(sys.argv[1], "w"), indent=1)
print({k: len(v) for k, v in out.items()}, [(l["size"], len(l["text"]), len(l["text"]) / l["size"]) for l in long], len(prose), len(source), [[len(t) for t in c] for c in chats])

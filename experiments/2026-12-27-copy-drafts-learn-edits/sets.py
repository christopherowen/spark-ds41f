#!/usr/bin/env python3
"""Make replay.py's input. Only counts are ever printed.

  sets.py recorded REPOSITORY LINEUP OUT   replies our engine wrote, from committed records (text)
  sets.py edits REPOSITORY COMMIT OUT      constructed: real commits and made-up edits (text)
  sets.py tokenize TOKENIZER IN OUT        text to tokens
  sets.py rewrites IN OUT                  whole Python files among the edits, cut to 1,600 tokens
  sets.py transcripts TOKENIZER IN OUT [FIRST COUNT]   agent transcripts that are tokens already

Text form: one conversation a line, ``parts`` = [[text, class or null], ...]; null is what the engine
reads, a class names what it writes.
"""
import difflib
import json
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

RIG = {
    "code": "Write a complete rate limiter package in Go with tests. Return the files.",
    "prose": "Write a memo to engineering leadership: buy more hardware or improve utilisation?",
    "structured": 'Return only a JSON array of objects {"index": n, "square": n*n} for n from 1.',
}
KIND = {"code": "plain code", "prose": "prose", "structured": "structured text"}


def recorded(repo, lineup, out):
    repo, n = Path(repo), Counter()
    rig = [("1017-tp4", repo / "experiments/2026-10-17-r6v/rigmark/r6v-tp4-1017-20261017T210421Z.json")]
    for name in ("1221-tp4", "1214-tp3"):
        rig.append((name, Path(lineup) / f"deepseek-v41-flash-1214-spark-ds41f-{name}" / "rigmark.json"))
    receipts = repo / "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts"
    with open(out, "w") as f:
        def put(name, group, parts):
            f.write(json.dumps({"id": name, "set": group, "parts": parts}) + "\n")
            n[group] += 1

        for name, path in rig:
            for kind, v in json.loads(path.read_text())["decode"].items():
                for r in v["runs"]:
                    put(f"rig-{name}-{kind}-{r['run']}", "ours: " + KIND[kind],
                        [[RIG[kind] + "\n", None], [r["output"], KIND[kind]]])
        for shape in ("tp4-ring", "tp3-triangle"):
            for line in open(receipts / shape / "evals/humanevalplus-samples.jsonl"):
                r = json.loads(line)
                text = r.get("content") or r.get("solution") or ""
                if text:
                    put(f"he-{shape}-{r.get('id') or r.get('task_id')}", "ours: small programs",
                        [["Solve the problem in Python.\n", None], [text, "plain code"]])
        logs = [(s, receipts / s / "evals/tool-eval-bench.json") for s in ("tp4-ring", "tp3-triangle")]
        logs += [(p.stem, p) for p in sorted((repo / "experiments/2026-10-01-tool-eval-independent/runs").glob("native-*.json"))]
        for name, path in logs:
            doc = json.loads(path.read_text())
            for s in doc.get("scores", doc).get("scenario_results", []):
                parts = tool_log(s.get("raw_log") or "")
                if any(k for _, k in parts):
                    put(f"tool-{name}-{s['scenario_id']}", "ours: tool use", parts)
    print(dict(n))


def tool_log(log):
    """A scenario's log as a conversation: thinking, calls and answers are the engine's."""
    fields = re.split(r"^(prompt|available_tools|assistant_reasoning_\d+|assistant_turn_\d+|user_follow_up_\d+|"
                      r"tool_calls_requested|tool_call|tool_result|final_answer|verdict|assistant|tool_choice)=", log, flags=re.M)
    parts, pending = [], []
    for key, value in zip(fields[1::2], fields[2::2]):
        value = value.strip("\n")
        if key in ("prompt", "available_tools") or key.startswith("user_follow"):
            parts.append([value + "\n", None])
        elif key.startswith("assistant_reasoning"):
            parts.append([value + "\n", "tool use: thinking"])
        elif key.startswith("assistant_turn"):
            if value:
                parts.append([value + "\n", "tool use: answers"])
        elif key == "tool_call":
            name, _, args = value.partition(" ")
            parts.append([f'<invoke name="{name}">{args}</invoke>\n', "tool use: calls"])
        elif key == "tool_result":
            pending.append(value)
            parts.append(["\n<result>" + value + "</result>\n", None])
    return parts


# ---- constructed edits -------------------------------------------------------------------------


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, check=True).stdout.decode("utf-8", "replace")


def commits(repo, head, want=80):
    """(name, before, after) of files that commits changed in a few places."""
    seen, files = [], Counter()
    log = git(repo, "log", "--no-merges", "--diff-filter=M", "--format=%x00%H", "--numstat", "-4000", head,
              "--", "*.py", "*.md", "*.json", "*.sh", "*.h", "*.cpp", "*.toml", "*.yaml")
    for block in log.split("\0")[1:]:
        lines = block.strip().split("\n")
        for row in lines[1:]:
            cols = row.split("\t")
            if len(cols) != 3 or not cols[0].isdigit():
                continue
            added, gone, path = int(cols[0]), int(cols[1]), cols[2]
            if not (1 <= added <= 40 and gone >= 1) or files[path] >= 2 or "manifests/" in path:
                continue
            try:
                old, new = git(repo, "show", f"{lines[0]}^:{path}"), git(repo, "show", f"{lines[0]}:{path}")
            except subprocess.CalledProcessError:
                continue
            if 1500 <= len(old) <= 16000:
                files[path] += 1
                seen.append((f"{lines[0][:9]}:{path}", old, new))
                if len(seen) == want:
                    return seen
    return seen


def hunks(old, new):
    a, b = old.splitlines(True), new.splitlines(True)
    for group in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(2):
        yield "".join(a[group[0][1] : group[-1][2]]), "".join(b[group[0][3] : group[-1][4]])


def edits(repo, head, out):
    n, rng = Counter(), random.Random(20261227)
    pairs = commits(repo, head)
    with open(out, "w") as f:
        def put(name, kind, prompt, answer):
            f.write(json.dumps({"id": name, "set": "constructed", "parts": [[prompt + "\n", None], [answer, kind]]}) + "\n")
            n[kind] += 1

        for name, old, new in pairs:
            put("file:" + name, "whole file, real commit", f"Make the change and return the whole file.\n{old}", new)
            calls = "".join(f'<invoke name="edit"><old>{a}</old><new>{b}</new></invoke>\n' for a, b in hunks(old, new))
            put("calls:" + name, "edit calls, real commit", f"Make the change with the edit tool.\n{old}", calls)
        named = 0
        for name, old, _ in pairs:
            if not name.endswith(".py") or named == 25:
                continue
            words = Counter(w for w in re.findall(r"[A-Za-z_][A-Za-z_0-9]{4,}", old))
            pick = [w for w, c in words.most_common(12) if 6 <= c <= 40 and w not in ("self", "False", "return", "import")]
            if not pick:
                continue
            word = rng.choice(pick[:4])
            to = rng.choice(["new_" + word, word + "_value", "".join(rng.sample("abcdefghiklmnoprstu", 7)) + "_id"])
            put("rename:" + name, "rename, made up", f"Rename {word} to {to} and return the whole file.\n{old}",
                re.sub(rf"\b{word}\b", to, old))
            named += 1
        first = "Ada Ben Cara Dev Ella Finn Gwen Hugo Iris Jack Kira Liam Mona Nils Olga Paul Rosa Sven Tara Umar".split()
        last = "Abbott Baker Castro Dietz Evans Fischer Garcia Hansen Ito Jensen Kowalski Lopez Moreau Novak Olsen".split()
        towns = "Berlin,Oslo,Lyon,Porto,Turin,Ghent,Bergen,Malmo,Graz,Leeds,Cork,Basel".split(",")
        for k in range(12):
            rows = [(i + rng.randrange(3), f"{rng.choice(first)} {rng.choice(last)}", rng.choice(towns),
                     f"{rng.randrange(20, 900)}.{rng.randrange(10, 99)}", rng.choice(["open", "paid", "late"])) for i in range(100, 124)]
            table = "id,name,city,amount,state\n" + "".join(",".join(map(str, r)) + "\n" for r in rows)
            asjson = "[\n" + ",\n".join(
                f'  {{"id": {r[0]}, "name": "{r[1]}", "city": "{r[2]}", "amount": {r[3]}, "state": "{r[4]}"}}' for r in rows) + "\n]\n"
            put(f"tojson:{k}", "table to JSON, made up", "Turn this table into JSON.\n" + table, asjson)
            put(f"totable:{k}", "JSON to table, made up", "Turn this JSON into a Markdown table.\n" + asjson,
                "| id | name | city | amount | state |\n|---|---|---|---|---|\n" + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows))
            old = "".join(f"  - name: worker-{i}\n    port: {8000 + i}\n    image: registry.local/app:2.{k}.1\n    replicas: {rng.randrange(1, 9)}\n" for i in range(20))
            put(f"config:{k}", "one field in every record, made up", f"Set the image tag to 2.{k + 1}.0 everywhere.\nservices:\n{old}",
                "services:\n" + old.replace(f"2.{k}.1", f"2.{k + 1}.0"))
            put(f"count:{k}", "numbered list, made up", f"Write {30} numbered test cases for step {k}.",
                "".join(f"def test_case_{i:03d}():\n    assert step_{k}({i * (k + 2)}) == expected[{i}]\n\n\n" for i in range(1, 31)))
    print(dict(n))


# ---- tokens ------------------------------------------------------------------------------------


def tokenize(tokenizer, source, out):
    from tokenizers import Tokenizer

    tok, n = Tokenizer.from_file(tokenizer), Counter()
    with open(out, "w") as f:
        for line in open(source):
            r = json.loads(line)
            ids, turns, kinds = [], [], []
            for text, kind in r["parts"]:
                new = tok.encode(text, add_special_tokens=False).ids
                if kind and new:
                    if turns and turns[-1][1] == len(ids):
                        turns[-1][1] += len(new)
                    else:
                        turns.append([len(ids), len(ids) + len(new)])
                    kinds.append([len(ids), len(ids) + len(new), kind])
                    n[kind] += len(new)
                ids += new
            f.write(json.dumps({"id": r["id"], "set": r["set"], "ids": ids, "turns": turns, "kinds": kinds}) + "\n")
    print({k: v for k, v in n.items()}, "tokens")


def rewrites(source, out, length=1600):
    """Whole Python files cut to the length of the recorded rewrites (copy-resume-after-edit, gate 2)."""
    n = 0
    with open(out, "w") as f:
        for line in open(source):
            r = json.loads(line)
            a, b = r["turns"][0]
            if r["kinds"][0][2] == "whole file, real commit" and r["id"].endswith(".py") and b - a >= length:
                r["ids"], r["turns"] = r["ids"][: a + length], [[a, a + length]]
                r["kinds"] = [[a, a + length, r["kinds"][0][2]]]
                f.write(json.dumps(r) + "\n")
                n += 1
    print(n, "files")


CALLS = {"write": "agent: file writes", "edit": "agent: file edits", "bash": "agent: commands", "codemode": "agent: commands"}


def transcripts(tokenizer, source, out, first=0, count=10**9):
    from replay import tokenizer as load

    _, table = load(tokenizer)
    n, replies = Counter(), 0
    with open(out, "w") as f:
        for k, line in enumerate(open(source)):
            if not first <= k < first + count:
                continue
            r = json.loads(line)
            ids, w = r["ids"], r["loss_weights"]
            turns, kinds, i = [], [], 0
            while i < len(ids):
                if w[i] <= 0:
                    i += 1
                    continue
                j = i
                while j < len(ids) and w[j] > 0:
                    j += 1
                turns.append([i, j])
                offs, text = [0], b""
                for t in ids[i:j]:
                    text += table[t]
                    offs.append(len(text))
                mark = ["agent: answers"] * (j - i)

                def paint(a, b, kind):
                    for t in range(j - i):
                        if offs[t] >= a and offs[t] < b:
                            mark[t] = kind

                end = text.find(b"</think>")
                if end >= 0:
                    paint(0, end + 8, "agent: thinking")
                for m in re.finditer(rb'invoke name="([^"]+)">(.*?)(?:invoke>|$)', text, re.S):
                    paint(m.start(), m.end(), CALLS.get(m[1].decode(), "agent: other calls"))
                a = 0
                for t in range(1, j - i + 1):
                    if t == j - i or mark[t] != mark[a]:
                        kinds.append([i + a, i + t, mark[a]])
                        n[mark[a]] += t - a
                        a = t
                i = j
            replies += len(turns)
            f.write(json.dumps({"id": f"t{k}", "set": "transcripts", "ids": ids, "turns": turns, "kinds": kinds}) + "\n")
    print(replies, "replies", dict(n), "tokens")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    {"recorded": recorded, "edits": edits, "tokenize": tokenize, "rewrites": rewrites,
     "transcripts": lambda a, b, c, d=0, e=10**9: transcripts(a, b, c, int(d), int(e))}[what](*rest)

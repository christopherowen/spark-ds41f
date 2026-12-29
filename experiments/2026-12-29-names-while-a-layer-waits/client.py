"""usage: client.py URL OUT.json OFF [SECONDS1 SECONDS2 SECONDS4]

Runs on the serving node, temperature 0. Three questions are asked twice, first while the file OFF is there (no dry runs) and then without it: the
answers must be the same. Then prose and code in turns, 256 tokens each: one request at a time for SECONDS1, two for SECONDS2, four for SECONDS4.

Last, about four minutes without dry runs, with every layer's routes and every request's tokens (the files OFF and ROUTES, beside each other): conversations about
a text of about 1,500 tokens, whose next turn is a new question or a tool's output, with the turns before it in memory. One agent alone, a talk of three turns and
one of two; two agents beside each other; three agents of whom two run at a time, so that a turn waits for the others' turns. Then two answers, one after
the other, that repeat a prose text word for word. The texts are this run's own answers and the standard library's source."""
import glob, hashlib, itertools, json, os, sys, threading, time, urllib.request, uuid
from concurrent.futures import ThreadPoolExecutor

URL, OUT, OFF = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
SECONDS = [float(s) for s in sys.argv[4:7]] or [150, 120, 120]
ROUTES = os.path.join(os.path.dirname(OFF), "routes")
Q = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json")))
MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]
result, lock, said = dict(started=time.strftime("%FT%TZ", time.gmtime()), requests=[], same={}), threading.Lock(), dict(prose=[], code=[])


def ask(name, question, n, at_once=1, before=(), salt=None, to_the_end=False):
    """``before``: the conversation's messages so far, ``salt``: its own, under which the engine finds their keys and values again."""
    body = dict(model=MODEL, messages=[*before, dict(role="user", content=question)], max_tokens=n, temperature=0, ignore_eos=not to_the_end, stream=True,
                stream_options={"include_usage": True}, cache_salt=salt or uuid.uuid4().hex, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = {}; text = ""
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                s = (c.get("delta") or {}).get("content") or ""
                if s: last = time.perf_counter(); first = first or last; text += s
    g = dict(name=name, at_once=at_once, question=question[:200], started=t0, ended=last, ttft=round(first - t0, 3), tps=round((usage["completion_tokens"] - 1) / (last - first), 2),
             prompt=usage["prompt_tokens"], cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"), talk=salt and salt[:8], out=usage["completion_tokens"], sha=hashlib.sha256(text.encode()).hexdigest()[:12])
    with lock:
        result["requests"].append(g); json.dump(result, open(OUT, "w"), indent=1)
        print(name, at_once, g["ttft"], g["tps"], g["prompt"], g["sha"], flush=True)
    return text


ask("warm-up", "Count from one to thirty.", 48)
twice = [("prose", Q["prose"][-1]), ("code", Q["code"][-1]), ("code", Q["code"][-2])]
without = [ask("without dry runs, " + k, q, 128) for k, q in twice]
os.remove(OFF)
for (k, q), text in zip(twice, without):
    same = ask("with dry runs, " + k, q, 128) == text
    result["same"][q[:60]] = same; print("same answer:", same, flush=True)
turns, turn = itertools.cycle([x for p, c in zip(Q["prose"][:-2], Q["code"][:-2]) for x in (("prose", p), ("code", c))]), threading.Lock()
for at_once, seconds in zip((1, 2, 4), SECONDS):
    until = time.time() + seconds

    def work():
        while time.time() < until:
            with turn: k, q = next(turns)
            said[k].append(ask(k, q, 256, at_once))

    threads = [threading.Thread(target=work) for _ in range(at_once)]
    for t in threads: t.start()
    for t in threads: t.join()

# --- conversations and copies: every layer's routes, no dry runs
open(OFF, "w").close(); open(ROUTES, "w").close()
TEST = """Output of the test run:

============================= test session starts ==============================
collected 14 items

tests/test_edge_cases.py ....F..F......                                   [100%]

=================================== FAILURES ===================================
_________________________________ test_empty_input _____________________________
    def test_empty_input():
>       assert process("") == []
E       AssertionError: assert None == []
tests/test_edge_cases.py:31: AssertionError
______________________________ test_nested_is_not_shared _______________________
    def test_nested_is_not_shared():
        a = {"x": [1, 2]}
        b = copy_of(a)
        b["x"].append(3)
>       assert a["x"] == [1, 2]
E       assert [1, 2, 3] == [1, 2]
tests/test_edge_cases.py:47: AssertionError
========================= 2 failed, 12 passed in 0.31s =========================

What do these two failures have in common, and what would you change first?"""
sources = [open(n, encoding="utf-8").read() for n in sorted(glob.glob(os.path.dirname(json.__file__) + "/../*.py"), key=os.path.getsize)[-60::12]]
notes = lambda i, n: "\n\n".join(said["prose"][j % len(said["prose"])] for j in range(i, i + n))


def talk(kind, i, turns):
    """The questions of a conversation. What comes second in it is a tool's output in half of them."""
    if kind == "code":
        questions = [f"Here is a file of our project. Name its two most important functions and say what each does.\n\n{sources[i][3000:9000]}", TEST, "Rewrite the first function so that it is easier to test, and show one test for it."]
        questions = questions if i % 2 == 0 else [questions[0], questions[2], TEST]
    else:
        questions = [f"These are my notes for a talk. Say in a few sentences what they are about.\n\n{notes(6 * i, 6)}", f"The search returned these passages:\n\n{notes(6 * i + 24, 2)}\n\nWhich of them fits my notes best, and why?", "Write the opening of the talk, two paragraphs, for listeners who know nothing about it."]
        questions = questions if i % 2 == 0 else [questions[0], questions[2], questions[1]]
    return dict(kind=kind, questions=questions[:turns], before=[], salt=uuid.uuid4().hex, turn=0)


def go_on(name, t, at_once):
    q = t["questions"][t["turn"]]
    answer = ask(f"{name}, {t['kind']}, turn {t['turn'] + 1}", q, 200, at_once, t["before"], t["salt"])
    t["before"] = [*t["before"], dict(role="user", content=q), dict(role="assistant", content=answer)]
    t["turn"] += 1


for t in (talk("code", 0, 3), talk("prose", 0, 2)):
    for _ in t["questions"]: go_on("one agent", t, 1); time.sleep(1)
pair = talk("prose", 1, 3), talk("code", 1, 3)
with ThreadPoolExecutor(2) as pool: list(pool.map(lambda t: [go_on("two agents", t, 2) for _ in t["questions"]], pair))
three = talk("code", 2, 3), talk("prose", 2, 3), talk("code", 3, 3)
for t in three: t["mine"] = threading.Lock()


def in_turn(t):
    with t["mine"]: go_on("three agents", t, 2)


with ThreadPoolExecutor(2) as pool: list(pool.map(in_turn, three * 3))
for i in (18, 24):
    text = notes(i, 6); copy = ask("copy, prose", f"Repeat the following text exactly, from its first character to its last, and write nothing else.\n\n{text}", 1800, to_the_end=True)
    print("copied word for word:", copy.strip() == text.strip(), flush=True)
os.remove(ROUTES)
json.dump(result, open(OUT, "w"), indent=1)
print("ok", len(result["requests"]), "requests; same answers:", list(result["same"].values()), flush=True)

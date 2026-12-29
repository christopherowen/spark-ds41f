"""usage: beside.py URL CONTAINER OUT.json SECONDS   In a checkout of the documents (docs/), one engine with switch.patch.

A long prompt beside running answers, by the longest chunk that may pause and the layers between two pauses:
"8192 3" as today, "16384 3", "32768 3", "32768 2", "32768 1".

One round of a variant: one answer runs, and after 60 tokens of it a prompt of about 75,000 tokens arrives (48 tokens of answer); 3 s after that a short question. The running answer goes
on until 120 tokens after the long prompt's first one, then it is broken off. The variants run in the order 1 2 3 4 5 5 4 3 2 1. Then, for the first, fourth and fifth, the same beside four answers, and four
prompts of 10,000 tokens at once. A round starts only if it fits into SECONDS.
"""
import glob, hashlib, json, os, subprocess, sys, threading, time, urllib.request, uuid

URL, CONTAINER, OUT, SECONDS = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
began = time.time()
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=30))["data"][0]["id"]
source = "".join(open(p).read() for p in sorted(glob.glob("docs/*.md")))
ASK = "Part 0. Say in a few sentences what this text is about.\n\n"
LONG = ASK + source[:262_000]
TENS = [ASK + source[at:at + 35_000] for at in (300_000, 340_000, 380_000, 420_000)]
RUNNING = ["Explain at length how tides form, why some coasts have two high tides a day, and what sailors made of it.",
           "Write a complete Go HTTP middleware that rate-limits requests per client IP with a token bucket, with comments and tests.",
           "Describe the history of the printing press and its effects, in detail.",
           "Explain how a compiler turns source code into machine code, step by step, with an example."]
SHORT = "What is the capital of Australia, and since when?"
VARIANTS = ("8192 3", "16384 3", "32768 3", "32768 2", "32768 1")


def drive():
    return next(int(line.split()[5]) for line in open("/proc/diskstats") if line.split()[2] == "nvme0n1") * 512 / 1e9


class Answer(threading.Thread):
    """One request: when each piece of its answer came."""
    def __init__(self, text, tokens):
        super().__init__(daemon=True)
        self.text, self.tokens, self.times, self.words, self.usage, self.error, self.stop = text, tokens, [], "", {}, None, False
        self.start()

    def run(self):
        body = dict(model=MODEL, messages=[dict(role="user", content=self.text)], max_tokens=self.tokens, temperature=0, ignore_eos=True, stream=True,
                    stream_options=dict(include_usage=True, continuous_usage_stats=True), chat_template_kwargs=dict(thinking=False, enable_thinking=False), cache_salt=uuid.uuid4().hex)
        request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        self.sent = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=900) as answer:
                for line in answer:
                    if self.stop:
                        break
                    if not line.startswith(b"data: {"):
                        continue
                    event = json.loads(line[6:]); self.usage = event.get("usage") or self.usage
                    for choice in event.get("choices") or []:
                        if part := (choice.get("delta") or {}).get("content"):
                            self.times.append((time.perf_counter(), self.usage.get("completion_tokens", 0))); self.words += part
        except Exception as error:  # a request that fails is a result too
            self.error = repr(error)[:300]

    def first(self):
        return round(self.times[0][0] - self.sent, 3) if self.times else None

    def reached(self, tokens):
        while self.is_alive() and not (self.times and self.times[-1][1] >= tokens):
            time.sleep(0.02)

    def between(self, start, end):
        """The gaps between two pieces that touch start to end, and the tokens that came then."""
        gaps = [b[0] - a[0] for a, b in zip(self.times, self.times[1:]) if b[0] > start and a[0] < end]
        tokens = [n for t, n in self.times if start <= t <= end]
        return gaps, (tokens[-1] - tokens[0] if tokens else 0)


def switch(variant):
    subprocess.run(["docker", "exec", "-u", "0", CONTAINER, "sh", "-c", f"echo '{variant}' > /tmp/beside"], check=True)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def beside(answers):
    running = [Answer(text, 4000) for text in RUNNING[:answers]]
    for a in running:
        a.reached(60)
    read = drive(); long = Answer(LONG, 48); time.sleep(3); short = Answer(SHORT, 16)
    while long.is_alive() and not long.times:
        time.sleep(0.02)
    read = drive() - read
    if not long.times:
        return dict(error=long.error, running=[a.error for a in running])
    start, end = long.sent, long.times[0][0]
    marks = [(a.times[-1][1] if a.times else 0) + 120 for a in running]
    long.join(); short.join()
    for a, mark in zip(running, marks):
        a.reached(mark); a.stop = True
    for a in running:
        a.join()
    got = [a.between(start, end) for a in running]
    gaps = sorted(g for gs, _ in got for g in gs)
    late = [a.between(end, end + 1e9) for a in running]
    return dict(prompt=long.usage.get("prompt_tokens"), first=long.first(), short=short.first(), read=round(read, 1), pauses=len(got[0][0]), longest=round(gaps[-1], 3), median=round(gaps[len(gaps) // 2], 3),
                tokens=[n for _, n in got], rate=round(sum(n for _, n in got) / (end - start), 2), rate_after=round(sum(n for _, n in late) / max(a.times[-1][0] - end for a in running), 2),
                gaps=[[round(g, 3) for g in gs] for gs, _ in got], answer=digest(long.words), short_answer=digest(short.words), running=[a.words for a in running],
                errors=[a.error for a in (long, short, *running) if a.error])


def tens():
    four = [Answer(text, 32) for text in TENS]
    for a in four:
        a.join()
    return dict(prompt=[a.usage.get("prompt_tokens") for a in four], first=sorted(a.first() or 0 for a in four), answer=digest("|".join(a.words for a in four)), errors=[a.error for a in four if a.error])


rounds, took = [], {}
PLAN = [*((v, "one answer") for v in VARIANTS + VARIANTS[::-1]), *((v, kind) for kind in ("four at once", "four answers") for v in (VARIANTS[0], VARIANTS[3], VARIANTS[4]))]
switch(VARIANTS[0])
for text in (RUNNING[0], RUNNING[1]):  # the first requests of an engine fill its slots
    Answer(text, 200).join()
alone = Answer(LONG, 48); alone.join(); print(f"not counted: the long prompt alone, {alone.usage.get('prompt_tokens')} tokens: {alone.first()} s", flush=True)
alone = Answer(LONG, 48); alone.join(); print(f"alone: {alone.first()} s, answer {digest(alone.words)}", flush=True)
for variant, kind in PLAN:
    if time.time() - began + took.get((variant, kind), max(took.values(), default=0)) + 10 > SECONDS:
        print(f"no time for {variant}, {kind}", flush=True); continue
    switch(variant); start = time.time()
    got = tens() if kind == "four at once" else beside(4 if kind == "four answers" else 1)
    took[(variant, kind)] = time.time() - start
    rounds.append(dict(variant=variant, kind=kind, at=time.strftime("%T", time.gmtime(start)), **got))
    json.dump(dict(alone=dict(first=alone.first(), answer=digest(alone.words)), rounds=rounds), open(OUT, "w"), indent=1)
    if kind == "four at once" or "first" not in got:
        print(f"{variant:9} {kind:13}", {k: v for k, v in got.items()}, flush=True)
    else:
        print(f"{variant:9} {kind:13} first token {got['first']:6.2f} s, {got['read']:4.0f} GB | short question {got['short']:5.2f} s | the answers: {got['pauses']} pauses, median {got['median']:.2f} s, longest {got['longest']:.2f} s, "
              f"{sum(got['tokens'])} tokens = {got['rate']:.2f}/s, after it {got['rate_after']:.1f}/s | {got['answer'][:6]} {got['errors'] or ''}", flush=True)
for what in ("answer", "short_answer"):
    print(what, "of the long prompt" if what == "answer" else "", "all the same" if len({r[what] for r in rounds if r["kind"] != "four at once" and what in r}) <= 1 else "DIFFERENT")
print("as alone:", all(r["answer"] == digest(alone.words) for r in rounds if r["kind"] != "four at once" and "answer" in r))
for n in range(4):  # each running answer, as far as two rounds both have it
    texts = [r["running"][n] for r in rounds if len(r.get("running", ())) > n and r["running"][n]]
    print(f"running answer {n}: {len(texts)} rounds,", "all the same" if all(a.startswith(b) or b.startswith(a) for a in texts for b in texts) else "DIFFERENT")
switch(VARIANTS[0])

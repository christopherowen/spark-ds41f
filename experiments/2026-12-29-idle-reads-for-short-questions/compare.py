"""usage: compare.py [--answers] DIR BOOT...   (boots named ARM-NUMBER; the first one's arm is the base)

--answers: only whether every boot gave the same answers to the same questions; exit code 1 if not.
Otherwise a table: for each kind of question the mean of each boot, and each arm against the base."""
import json, pathlib, re, sys

args = sys.argv[1:]; only = args[0] == "--answers"; folder, *boots = args[only:]
data = {b: json.load(open(pathlib.Path(folder) / b / "client.json"))["groups"] for b in boots}
answers = {b: [(g["name"], [(r["prompt"], r["out"], r["sha"]) for r in g["requests"]]) for g in groups] for b, groups in data.items()}
wrong = [b for b in boots if answers[b] != answers[boots[0]]]
total = sum(len(g[1]) for g in answers[boots[0]])
print(f"answers: {total}, " + ("the same in every boot" if not wrong else f"NOT the same as {boots[0]}: {', '.join(wrong)}"))
if only or wrong:
    sys.exit(bool(wrong))
arms = list(dict.fromkeys(b.rsplit("-", 1)[0] for b in boots))
names = [n for n in dict.fromkeys(g["name"] for g in data[boots[0]]) if n not in ("warm", "next-first")]
mean = lambda x: sum(x) / len(x)
for field, title in (("ttft", "first token, s"), ("tps", "tokens per second after it"), ("gb_first", "GB read before it"), ("gb_idle", "GB read in the pause"),
                     ("gb_decode", "GB read after it")):
    print(f"\n{title:28s}" + "".join(f"{b:>10s}" for b in boots) + "".join(f"{a:>10s}" for a in arms[1:]))
    for n in names:
        of = {b: mean([g[field] for g in data[b] if g["name"] == n]) for b in boots}
        arm = {a: mean([of[b] for b in boots if b.rsplit("-", 1)[0] == a]) for a in arms}
        ratio = "".join(f"{100 * (arm[a] / arm[arms[0]] - 1):+9.1f}%" if arm[arms[0]] else f"{'-':>10s}" for a in arms[1:])
        print(f"{n:28s}" + "".join(f"{of[b]:10.3f}" for b in boots) + ratio)
print("\nin the logs, for each idle time: experts read, ms to choose them, ms that the next step waited")
for b in boots:
    found = [tuple(map(float, m)) for m in re.findall(r"Read (\d+) of \d+ experts in [\d.]+ s while nothing ran: choosing them took ([\d.]+) ms, and the next step waited ([\d.]+) ms",
                                                      open(pathlib.Path(folder) / b / "engine.log", errors="replace").read())]
    if found:
        middle = lambda k: sorted(x[k] for x in found)[len(found) // 2]
        print(f"  {b}: {len(found)} times, middle {middle(0):.0f}, {middle(1):.1f} ms, {middle(2):.1f} ms; most {max(x[0] for x in found):.0f}, {max(x[1] for x in found):.1f} ms, {max(x[2] for x in found):.1f} ms")

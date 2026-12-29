#!/usr/bin/env python3
"""compare.py CLIENT.json   What the boot has to show: equal answers and scores, the lowest memory of each part, whether ten rising prompts with scores level off, how
long the lent slots stayed without memory, the prompt of 41,227 tokens in both places, and who holds the memory after each part."""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(sys.argv[1])); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
stack, window = REPO + "/experiments/2026-12-28-one-spark-gains", REPO + "/experiments/2026-12-29-window-blocks-and-freed-memory/results/boot-2"
boot = json.load(open(sys.argv[1])); rows = boot["requests"]
of = lambda name: [r for r in rows if r["group"] == name]
print("stopped:", boot["stopped"])
print("recorded answers:", subprocess.run([sys.executable, stack + "/same.py", stack + "/results/stack/base-2/client.json", sys.argv[1]], capture_output=True, text=True).stdout.strip())
# The scores of `freed-1` (exp/2026-12-29-memory-of-many-lengths) and the answers of the window blocks' second start.
known = {("rising", 330): "78f3fe7a5ae6", ("rising", 560): "68fd8f34eac4", ("rising", 800): "c850e853284d"}
for path, name, group in (("full.json", "full", "full"), ("client.json", "edge-long", "41K-first"), ("client.json", "edge-long", "41K-after")):
    known.update({(group, q["prompt"]): q["sha"] for g in json.load(open(f"{window}/{path}"))["groups"] if g["name"] == name for q in g["requests"]})
for r in rows:
    want = known.pop((r["group"], r["prompt"]), None)
    if want: print(f"  {r['group']}, {r['prompt']} tokens: {'equal' if want == r['sha'] else 'DIFFERENT'}")
print("  not sent, or with another number of tokens:", list(known) or "none")
again = [(a["sha"] == b["sha"], b["prompt"]) for b in of("scores") for a in of("rising") if a["prompt"] == b["prompt"]]
print(f"  scores after the full context as before it: {sum(ok for ok, _ in again)} of {len(again)}", [n for ok, n in again if not ok] or "")
print("lowest available memory in GiB, in brackets with the CPUs' lists:")
if boot["groups"]: print(f"  recorded answers {min(g['available_gib'] for g in boot['groups'] if 'available_gib' in g):.2f}")
for name in dict.fromkeys(r["group"] for r in rows):
    print(f"  {name}: {min(r['lowest_gib'] for r in of(name)):.2f} ({min(r['lowest_with_lists_gib'] for r in of(name)):.2f}); at the end of each, with the lists: " + ", ".join(f"{r['prompt']}: {r['end_with_lists_gib']:.2f}" for r in of(name)))
for r in rows:
    if "slots_back_s" in r: print(f"{r['group']}: {r['prompt']} tokens, first token after {r['first_s']} s, lent slots back {r['slots_back_s']} s after it, {r['tok_s']} tok/s")
print("anonymous memory of the API server, the engine and the client, and what is available, in MiB:")
for q in boot.get("points", []): print(f"  {q['name']}: " + ", ".join(f"{k} {q.get(k)}" for k in ("server", "engine", "client", "available", "with_lists")))
full = next((q for q in boot.get("points", []) if q["name"] == "before the full context"), None)
if full: print("  the first 20 s of the full context:", *(f"{c['at'] - full['at']:.1f} s: " + "/".join(str(c.get(k)) for k in ("server", "engine", "client", "available")) for c in boot["curve"] if 0 <= c["at"] - full["at"] <= 20), sep="\n    ")
print("held after each part, in GiB:")
for part in ("recorded", "rising", "41K-first", "full", "scores", "mid", "41K-after", "end"):
    try: text = open(f"{HERE}/memory-{part}.txt").read()
    except OSError: continue
    who = lambda word: next((float(l.split()[0]) for l in text.splitlines() if word in l and " anon " in l), 0)
    cuda = max([int(m) for m in re.findall(r"^\d+, (\d+) MiB", text, re.M)] or [0]) / 1024
    print(f"  {part}: CUDA {cuda:.2f}, engine process {who('EngineCore'):.2f}, API server {who('vllm serve'):.2f}, " + ", ".join(f"{k} {m[1]}" for k in ("MemAvailable", "Cached", "Slab", "SUnreclaim", "SecPageTables") if (m := re.search(rf"'{k}': ([\d.]+)", text))))
print("next turns:", *boot.get("next_turns", ["not asked"]), sep="\n  ")

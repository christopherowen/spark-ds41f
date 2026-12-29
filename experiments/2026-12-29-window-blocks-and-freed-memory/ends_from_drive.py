"""usage: ends_from_drive.py URL SAVED.json   The ends of conversations on the drive, in one run of the engine. Run it after a prompt of nearly the full context,
which takes every block of the pool, and after next_turns.py restarted, which asked the two conversations of SAVED.json. Their third turn then has nothing
in memory: it goes on from its end on the drive. The same conversation asked again under another salt goes on from memory, and the third turn computed
whole is the other end of the scale. From the drive has to equal from memory to the bit."""
import importlib.util, json, re, sys, urllib.request
from pathlib import Path

URL, saved = sys.argv[1], json.load(open(sys.argv[2]))["saved"]
spec = importlib.util.spec_from_file_location("next_turns", Path(__file__).parents[1] / "2026-12-29-proven-for-candidate-91/next_turns.py")
source = Path(spec.origin).read_text().split('if sys.argv[1] == "first":')[0].replace("URL = sys.argv[2]", "URL = sys.argv[1]")
exec(source.replace("first=choice", 'top=choice["logprobs"]["top_logprobs"], first=choice'))


def counts():
    text = urllib.request.urlopen(URL + "/metrics", timeout=60).read().decode()
    return {n: sum(float(v) for v in re.findall(rf"^vllm:{n}(?:_total)?{{[^}}]*}} (\S+)$", text, re.M)) for n in ("prefix_cache_hits", "external_prefix_cache_hits")}


question = ids("\n\nWhat would speak against it? One sentence.\n\n")
for row in saved:
    # The second turn's words, as the engine gave them after the restart; the prompt again, under a salt of its own, gives the same ones.
    other = new()
    before = counts()
    second = row["whole"]["ids"]
    tokens = row["tokens"] + second + question
    drive = ask(tokens, row["salt"], 48)
    after = counts()
    again = ask(row["tokens"], other, 48)["ids"] == second
    memory, whole = ask(tokens, other, 48), ask(tokens, new(), 48)
    print(f"third turn, {len(tokens):,} tokens: from the drive {drive['cached']:,} cached in {drive['seconds']} s (hits: memory {after['prefix_cache_hits'] - before['prefix_cache_hits']:,.0f}, "
          f"drive {after['external_prefix_cache_hits'] - before['external_prefix_cache_hits']:,.0f}); from memory {memory['cached']:,} cached in {memory['seconds']} s, second answer again "
          f"{'the same' if again else 'OTHER WORDS'}; whole {whole['seconds']} s", flush=True)
    print(f"  from the drive against from memory: {same(drive, memory)}; against whole: {same(drive, whole)}", flush=True)
    n = next((i for i, (x, y) in enumerate(zip(drive["ids"], whole["ids"])) if x != y), None)
    if n is not None:  # how close the two words were, on each side
        words = [f"token_id:{t['ids'][n]}" for t in (drive, whole)]
        for name, t in (("drive", drive), ("memory", memory), ("whole", whole)):
            print(f"    word {n}, {name}: " + ", ".join(f"{w} {t['top'][n].get(w, float('nan')):.3f}" for w in words), flush=True)
print("ok")

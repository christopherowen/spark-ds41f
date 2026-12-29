"""How many token rows cover what an engine writes? usage: token_rows.py RECORDED.json TOKENIZER.json ROOT...
RECORDED: texts and token ids of recorded answers. ROOT: folders whose text files choose the fixed set (not the answers')."""
import collections, json, pathlib, random, sys
from tokenizers import Tokenizer
rec = json.load(open(sys.argv[1])); tok = Tokenizer.from_file(sys.argv[2])
answers = [t for _, t in rec["ids"]] + [tok.encode(t, add_special_tokens=False).ids for _, _, t in rec["texts"]]
total = sum(map(len, answers)); print("vocabulary", tok.get_vocab_size(), "answers", len(answers), "tokens", total)
count = collections.Counter(t for a in answers for t in a)
print("different tokens in the answers", len(count))
for share in (.99, .999, .9999):
    seen = n = 0
    for _, c in count.most_common():
        seen += c; n += 1
        if seen >= share * total: break
    print(f"  the answers' own {n} most frequent cover {share:.2%}")
for k in (8, 16, 32, 48, 64, 96):
    print(f"  ids below {k}K: {sum(c for t, c in count.items() if t < k * 1024) / total:.3%}")
other = collections.Counter(); read = 0
for root in sys.argv[3:]:
    for p in pathlib.Path(root).rglob("*"):
        if p.suffix in (".py", ".md", ".txt", ".rst", ".js", ".ts", ".c", ".h", ".cpp", ".rs", ".go", ".sh", ".json", ".html") and p.is_file() and p.stat().st_size < 400_000 and read < 120_000_000:
            text = p.read_text(errors="replace"); read += len(text); other.update(tok.encode(text, add_special_tokens=False).ids)
print("other text", read, "characters,", sum(other.values()), "tokens,", len(other), "different")
order = [t for t, _ in other.most_common()]
for k in (4, 8, 16, 32):
    hot = set(order[: k * 1024]); miss = sum(c for t, c in count.items() if t not in hot)
    low = set(order[: k * 512]); low |= set([t for t in range(k * 4096) if t not in low][: k * 1024 - len(low)])
    print(f"  its {k}K most frequent: {miss / total:.3%} of the answers' tokens missing, one in {total / max(miss, 1):.0f}; half of them and low ids: {sum(c for t, c in count.items() if t not in low) / total:.3%}")
for k in (4, 8, 16, 32):  # rows kept as they are used, the one unused longest goes
    rates = []
    for seed in range(5):
        random.Random(seed).shuffle(answers); kept = collections.OrderedDict((t, 0) for t in reversed(order[: k * 1024])); miss = 0
        for a in answers:
            for t in a:
                if t in kept: kept.move_to_end(t)
                else:
                    miss += 1; kept[t] = 0
                    if len(kept) > k * 1024: kept.popitem(last=False)
        rates.append(miss / total)
    print(f"  {k}K rows that follow use, from the same start: {sum(rates) / 5:.3%} missing, one in {5 / sum(rates):.0f}")

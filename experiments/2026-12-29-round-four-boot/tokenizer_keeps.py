"""What a process keeps after it has tokenized a text of 3.4 million characters: tokenizer_keeps.py TOKENIZER.json REPO [x]   With a third argument it runs
in a thread of its own, as in the API server. Anonymous memory (RssAnon) in MiB. No engine and no GPU."""
import ctypes, gc, glob, sys, threading, time
from tokenizers import Tokenizer
rss = lambda: next(int(l.split()[1]) // 1024 for l in open("/proc/self/status") if l.startswith("RssAnon"))
top = [0]; go = [True]
def watch():
    while go[0]: top[0] = max(top[0], rss()); time.sleep(.01)
tok = Tokenizer.from_file(sys.argv[1]); source = "".join(open(p, errors="replace").read() for p in sorted(glob.glob(sys.argv[2] + "/experiments/2026-1[01]*/README.md"))) * 3
text = source[:3_400_000]; print("start", rss(), "characters", len(text))
threading.Thread(target=watch, daemon=True).start()
def once(fast):
    top[0] = 0; t = time.time()
    if fast: ids = tok.encode_batch_fast([text], add_special_tokens=False)[0].ids
    else: ids = tok.encode(text, add_special_tokens=False).ids
    n = len(ids); took = time.time() - t; held = rss(); del ids; gc.collect(); after = rss()
    print(f"{'batch_fast' if fast else 'encode'}: {n} tokens in {took:.2f} s, most {top[0]}, with the IDs {held}, after {after}", end="")
    return after
libc = ctypes.CDLL("libc.so.6")
def run():
    for fast in (True, True, False, False):
        once(fast); print()
    t = time.time(); libc.malloc_trim(0); print(f"after malloc_trim {rss()}, {1000 * (time.time() - t):.0f} ms")
    once(True); t = time.time(); libc.malloc_trim(0); print(f"; malloc_trim {rss()}, {1000 * (time.time() - t):.0f} ms")
if len(sys.argv) > 3:
    th = threading.Thread(target=run); th.start(); th.join()
else: run()

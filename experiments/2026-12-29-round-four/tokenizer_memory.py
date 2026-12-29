"""usage: tokenizer_memory.py SNAPSHOT TEXTS   What a process keeps after it has turned a prompt of about a million tokens into token ids, without an engine:
the size of the process (RSS, MiB) before, while the ids are there, after they are dropped, and after malloc_trim(0). Once in the main thread and
once in a pool of threads, as the API server does it. For the 0.6 GiB that are missing after a prompt of nearly the full context."""
import ctypes, gc, glob, sys
from concurrent.futures import ThreadPoolExecutor

from vllm.tokenizers import get_tokenizer


def rss():
    return next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmRSS")) / 1024


tokenizer = get_tokenizer(sys.argv[1], tokenizer_mode="deepseek_v41")
text = ("".join(open(p).read() for p in sorted(glob.glob(sys.argv[2] + "/*.md"))) * 9)[:3_400_000]
trim = ctypes.CDLL("libc.so.6").malloc_trim
tokenizer.encode("warm")
print(f"{type(tokenizer).__name__}, {len(text):,} characters; before: {rss():,.0f} MiB", flush=True)
with ThreadPoolExecutor(8) as pool:
    for name, encode in (("main thread", tokenizer.encode), ("pool", lambda t: pool.submit(tokenizer.encode, t).result())):
        for i in range(4):
            ids = encode(text)
            here, count = rss(), len(ids)
            del ids
            gc.collect()
            print(f"{name}, {i + 1}: {count:,} tokens, {here:,.0f} MiB with the ids, {rss():,.0f} after", flush=True)
        trim(0)
        print(f"{name}: {rss():,.0f} after malloc_trim(0)", flush=True)

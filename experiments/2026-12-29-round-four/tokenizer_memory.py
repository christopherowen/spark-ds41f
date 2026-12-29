"""usage: tokenizer_memory.py SNAPSHOT TEXTS   What a process keeps after it has turned a prompt of about a million tokens into token ids, without an engine:
its anonymous memory (RssAnon, MiB) while the ids are there, after they are dropped, some seconds later, after malloc_trim(0), and with the tokenizer's cache
of words emptied. Once in the main thread and once in a pool of eight threads, as the API server does it. For the 0.6 GiB that are missing after a prompt of
nearly the full context."""
import ctypes, gc, glob, json, sys, time
from concurrent.futures import ThreadPoolExecutor

from vllm.tokenizers import get_tokenizer

libc = ctypes.CDLL("libc.so.6")


def held():
    return next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("RssAnon")) / 1024


tokenizer = get_tokenizer(sys.argv[1], tokenizer_mode="deepseek_v41")
text = ("".join(open(p).read() for p in sorted(glob.glob(sys.argv[2] + "/*.md"))) * 9)[:3_400_000]
tokenizer.encode("warm")
print(f"{type(tokenizer).__name__}, {len(text):,} characters; before: {held():,.0f} MiB", flush=True)
with ThreadPoolExecutor(8) as pool:
    for name, encode in (("main thread", tokenizer.encode), ("pool", lambda t: pool.submit(tokenizer.encode, t).result())):
        for i in range(4):
            ids = encode(text)
            here, count = held(), len(ids)
            del ids
            gc.collect()
            print(f"{name}, {i + 1}: {count:,} tokens, {here:,.0f} MiB with the ids, {held():,.0f} after", flush=True)
        time.sleep(4)
        waited = held()
        libc.malloc_trim(0)
        print(f"{name}: {waited:,.0f} after 4 s, {held():,.0f} after malloc_trim(0)", flush=True)
    body = json.dumps(dict(prompt=text)).encode()
    for _ in range(3):
        got = json.loads(body)
    del got, body
    gc.collect()
    print(f"after three times JSON of the text: {held():,.0f} MiB", flush=True)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    model = getattr(backend, "model", None)
    clear = getattr(model, "_clear_cache", None)
    print(f"tokenizer's model: {type(model).__name__}, can clear its cache: {clear is not None}", flush=True)
    if clear is not None:
        clear()
        libc.malloc_trim(0)
        print(f"cache of words emptied: {held():,.0f} MiB", flush=True)

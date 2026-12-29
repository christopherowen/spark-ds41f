"""usage: tokenizer_memory.py SNAPSHOT TEXTS   What a process keeps after it has turned a prompt of about a million tokens into token ids, without an engine:
its anonymous memory (RssAnon, MiB) while the ids are there and after they are dropped; then, some seconds later, how much of it the C library holds free,
and what is left after malloc_trim(0) and how long that takes. The four ways: a chat message as the server encodes it and plain text, in the main thread
and in a pool of eight threads, as the API server does it. For the 0.6 GiB that are missing after a prompt of nearly the full context."""
import ctypes, gc, glob, json, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor

from vllm.tokenizers import get_tokenizer

libc = ctypes.CDLL("libc.so.6")


class Mallinfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()]


libc.mallinfo2.restype = Mallinfo2  # the main arena only


def held():
    return next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("RssAnon")) / 1024


tokenizer = get_tokenizer(sys.argv[1], tokenizer_mode="deepseek_v41")
text = ("".join(open(p).read() for p in sorted(glob.glob(sys.argv[2] + "/*.md"))) * 9)[:3_400_000]
chat = lambda t: tokenizer.apply_chat_template([dict(role="user", content=t)], tokenize=True, add_generation_prompt=True)
pool = ThreadPoolExecutor(8)
tokenizer.encode("warm")
print(f"{type(tokenizer).__name__}, {len(text):,} characters; before: {held():,.0f} MiB", flush=True)
for name, encode in (
    ("chat, pool", lambda t: pool.submit(chat, t).result()),
    ("text, pool", lambda t: pool.submit(tokenizer.encode, t).result()),
    ("chat, main thread", chat),
    ("text, main thread", tokenizer.encode),
):
    try:
        for i in range(4):
            start = time.monotonic()
            ids = encode(text)
            here, count, took = held(), len(ids), time.monotonic() - start
            del ids
            gc.collect()
            print(f"{name}, {i + 1}: {count:,} tokens in {took:.1f} s, {here:,.0f} MiB with the ids, {held():,.0f} after", flush=True)
        time.sleep(3)
        waited, free = held(), libc.mallinfo2().fordblks / (1 << 20)
        start = time.monotonic()
        libc.malloc_trim(0)
        took = (time.monotonic() - start) * 1000
        print(f"{name}: {waited:,.0f} MiB after 3 s, {free:,.0f} of it free in the main arena; {held():,.0f} after malloc_trim(0), which took {took:.0f} ms", flush=True)
    except Exception:
        traceback.print_exc()
body = json.dumps(dict(prompt=text)).encode()
for _ in range(3):
    got = json.loads(body)
del got, body
gc.collect()
print(f"three times the text from JSON: {held():,.0f} MiB after", flush=True)
backend = getattr(tokenizer, "backend_tokenizer", None)
clear = getattr(getattr(backend, "model", None), "_clear_cache", None)
if clear is not None:
    clear()
    libc.malloc_trim(0)
print(f"cache of words {'emptied' if clear else 'has no way to empty it'}: {held():,.0f} MiB after", flush=True)
pool.shutdown()

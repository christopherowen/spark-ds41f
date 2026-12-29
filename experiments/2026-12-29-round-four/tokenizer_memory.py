"""usage: tokenizer_memory.py SNAPSHOT TEXTS [small]   What a process keeps after it has turned a prompt of about a million tokens into token ids, without an engine:
its anonymous memory (RssAnon, MiB) while the ids are there and after they are dropped; then, some seconds later, how much of it the C library holds free,
and what is left after malloc_trim(0) and how long that takes. The four ways: a chat message as the server encodes it and plain text, in the main thread
and in a pool of eight threads, as the API server does it. Then what the tokenizer's own caches of pieces hold, by their count and in truth. With "small" the
caches keep the ids as 32-bit numbers instead of Python's (the repair to try); the ids' checksum must be the same as without. For the 0.6 GiB that are missing after a prompt of nearly the full context."""
import array, ctypes, gc, glob, hashlib, json, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor

from vllm.tokenizers import deepseek_v41, get_tokenizer

libc = ctypes.CDLL("libc.so.6")


class Mallinfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()]


libc.mallinfo2.restype = Mallinfo2  # the main arena only


def held():
    return next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("RssAnon")) / 1024


def caches():
    """MiB in the caches of pieces: as they count it, and in truth."""
    all_ = [c for d in (deepseek_v41._SEGMENT_CACHES, deepseek_v41._PLAIN_CACHES) for c in d.values()]
    items = [(k, v) for c in all_ for k, v in c.items()]
    true = sum(sys.getsizeof(k) + sys.getsizeof(v) + (0 if isinstance(v, array.array) else 32 * len(v)) for k, v in items)
    return f"{len(items)} pieces, {sum(c.total_bytes for c in all_) / (1 << 20):,.0f} MiB by their count, {true / (1 << 20):,.0f} in truth"


if "small" in sys.argv:
    keep = deepseek_v41._BoundedPieceCache.__setitem__
    deepseek_v41._BoundedPieceCache.__setitem__ = lambda self, key, ids: keep(self, key, array.array("I", ids))
tokenizer = get_tokenizer(sys.argv[1], tokenizer_mode="deepseek_v41")
text = ("".join(open(p).read() for p in sorted(glob.glob(sys.argv[2] + "/*.md"))) * 9)[:3_400_000]
chat = lambda t: tokenizer.apply_chat_template([dict(role="user", content=t)], tokenize=True, add_generation_prompt=True)
plain = lambda t: tokenizer(t)["input_ids"]
pool = ThreadPoolExecutor(8)
tokenizer.encode("warm")
print(f"{type(tokenizer).__name__}, {len(text):,} characters; before: {held():,.0f} MiB", flush=True)
for name, encode in (
    ("chat, pool", lambda t: pool.submit(chat, t).result()),
    ("text, pool", lambda t: pool.submit(plain, t).result()),
    ("chat, main thread", chat),
    ("text, main thread", plain),
):
    try:
        for i in range(4):
            start = time.monotonic()
            ids = encode(text[i * 1000:])  # a little shorter each time, as a client that looks for the right length
            here, count, took = held(), len(ids), time.monotonic() - start
            sha = hashlib.sha256(array.array("I", ids).tobytes()).hexdigest()[:12]
            del ids
            gc.collect()
            print(f"{name}, {i + 1}: {count:,} tokens in {took:.1f} s, {here:,.0f} MiB with the ids, {held():,.0f} after, ids {sha}", flush=True)
        time.sleep(3)
        waited, free = held(), libc.mallinfo2().fordblks / (1 << 20)
        start = time.monotonic()
        libc.malloc_trim(0)
        took = (time.monotonic() - start) * 1000
        print(f"{name}: {waited:,.0f} MiB after 3 s, {free:,.0f} of it free in the main arena; {held():,.0f} after malloc_trim(0), which took {took:.0f} ms; {caches()}", flush=True)
    except Exception:
        traceback.print_exc()
body = json.dumps(dict(prompt=text)).encode()
for _ in range(3):
    got = json.loads(body)
del got, body
gc.collect()
print(f"three times the text from JSON: {held():,.0f} MiB after", flush=True)
for cache in (*deepseek_v41._SEGMENT_CACHES.values(), *deepseek_v41._PLAIN_CACHES.values()):
    cache.clear()
gc.collect()
libc.malloc_trim(0)
print(f"caches of pieces emptied: {held():,.0f} MiB after", flush=True)
clear = getattr(getattr(getattr(tokenizer, "backend_tokenizer", None), "model", None), "_clear_cache", None)
if clear is not None:
    clear()
    libc.malloc_trim(0)
print(f"cache of words {'emptied' if clear else 'has no way to empty it'}: {held():,.0f} MiB after", flush=True)
pool.shutdown()

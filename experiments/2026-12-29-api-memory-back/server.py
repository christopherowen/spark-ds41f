"""usage: server.py launch render ...   vLLM's own command line, with one more thread that answers on the socket /tmp/memory: what the process holds, and ways to give it back.
Commands: held, info (the C library's arenas and Python's), collect (gc), trim (malloc_trim), mimalloc (PyTorch's allocator), pieces and words (the tokenizer's caches), list CPU (this thread's CPU list)."""
import ctypes, gc, io, os, re, socket, sys, tempfile, threading, time

libc = ctypes.CDLL("libc.so.6")
libc.malloc_info.argtypes = [ctypes.c_int, ctypes.c_void_p]
libc.fopen.restype = libc.open_memstream.restype = ctypes.c_void_p
libc.fopen.argtypes, libc.fclose.argtypes = [ctypes.c_char_p, ctypes.c_char_p], [ctypes.c_void_p]


def held():
    rows = {l.split(":")[0]: int(l.split()[1]) / 1024 for l in open("/proc/self/status") if l.startswith(("RssAnon", "Threads", "RssFile"))}
    return f"{rows['RssAnon']:.0f} MiB anonymous"


def info():
    path = tempfile.mktemp()
    file = libc.fopen(path.encode(), b"w")
    libc.malloc_info(0, file)
    libc.fclose(file)
    text = open(path).read()
    os.unlink(path)
    heaps = text.split("<heap nr=")[1:]
    rows = []
    for nr, heap in enumerate(heaps):
        free = sum(int(n) for n in re.findall(r'<total type="(?:fast|rest)" count="\d+" size="(\d+)"', heap))
        size = int(re.search(r'<system type="current" size="(\d+)"', heap).group(1))
        if size > 8 << 20:
            rows.append(f"{nr}: {size >> 20} of which free {free >> 20}")
    mapped = re.search(r'<total type="mmap" count="(\d+)" size="(\d+)"', text)
    err, saved = tempfile.TemporaryFile(), os.dup(2)
    sys.stderr.flush()
    os.dup2(err.fileno(), 2)
    try:
        sys._debugmallocstats()
    finally:
        os.dup2(saved, 2)
        os.close(saved)
    err.seek(0)
    stats = err.read().decode(errors="replace")
    keep = [" ".join(l.split()) for l in stats.splitlines() if re.search(r"arenas allocated (total|current)|# arenas|bytes in (allocated|available) blocks|unused pools|free (Py|\d)", l)]
    return f"{held()}; C library, arenas above 8 MiB: {'; '.join(rows)}; mapped alone: {mapped.group(1)} with {int(mapped.group(2)) >> 20} MiB; Python: {'; '.join(keep)}"


def pieces():
    from vllm.tokenizers import deepseek_v41
    count = 0
    for caches in (deepseek_v41._SEGMENT_CACHES, deepseek_v41._PLAIN_CACHES):
        for cache in caches.values():
            count += len(cache)
            cache.clear()
    return f"{count} pieces dropped"


def words():
    import tokenizers
    done = 0
    for thing in gc.get_objects():
        if isinstance(thing, tokenizers.Tokenizer) and hasattr(thing.model, "_clear_cache"):
            thing.model._clear_cache()
            done += 1
    return f"cache of words emptied in {done} tokenizers"


def mimalloc():
    import glob
    from pathlib import Path
    import torch
    collect = getattr(ctypes.CDLL(str(Path(torch.__file__).parent / "lib" / "libc10.so")), "mi_collect", None)
    if collect is None:
        return "PyTorch has no mimalloc"
    collect.argtypes = [ctypes.c_bool]
    collect(True)
    return "collected"


def answer(command):
    before, start = held(), time.monotonic()
    name = command.split()[0]
    did = {"held": lambda: "", "info": info, "collect": lambda: f"{gc.collect()} objects", "trim": lambda: f"returned {libc.malloc_trim(0)}",
           "pieces": pieces, "words": words, "mimalloc": mimalloc}[name]()
    took = (time.monotonic() - start) * 1000
    return f"{name}: {before} before, {held()} after, {took:.0f} ms; {did}"


def listen():
    with socket.socket(socket.AF_UNIX) as server:
        server.bind("/tmp/memory")
        server.listen()
        while True:
            client, _ = server.accept()
            with client:
                try:
                    client.sendall(answer(client.recv(200).decode()).encode())
                except Exception as error:
                    client.sendall(f"failed: {error!r}".encode())


if __name__ == "__main__":
    threading.Thread(target=listen, daemon=True).start()
    from vllm.entrypoints.cli.main import main
    sys.argv[0] = "vllm"
    main()

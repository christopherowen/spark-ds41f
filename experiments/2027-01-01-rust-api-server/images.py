#!/usr/bin/env python3
"""images.py URL: images while little memory is left. Right after after.py; about a minute, temperature 0.

Eight requests together with an image each that nobody sent before, twice, with a long prompt between them; then one request with six images, and three times one image at an engine at rest."""
import base64, json, random, struct, sys, threading, time, urllib.request, zlib

URL = sys.argv[1].rstrip("/")


def png(width, height, seed):
    """Coloured rectangles over a gradient."""
    rng = random.Random(seed)
    boxes = [(rng.randrange(width), rng.randrange(height), rng.randrange(80, 500), rng.randrange(80, 400), bytes(rng.randrange(256) for _ in range(3))) for _ in range(12)]
    rows = []
    for y in range(height):
        row = bytearray(bytes((y * 255 // height, 90, 200)) * width)
        for x, top, w, h, colour in boxes:
            if top <= y < top + h:
                end = min(width, x + w)
                row[3 * x:3 * end] = colour * (end - x)
        rows.append(b"\0" + bytes(row))
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(b"".join(rows), 6)) + part(b"IEND", b"")


def ask(content, out, k, tokens=48):
    body = json.dumps(dict(model="deepseek-v4.1-flash", messages=[dict(role="user", content=content)], max_tokens=tokens, temperature=0, ignore_eos=True)).encode()
    start = time.time()
    with urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=600) as r:
        out[k] = (json.load(r)["usage"], time.time() - start)


def image(seed):
    return dict(type="image_url", image_url=dict(url="data:image/png;base64," + base64.b64encode(png(1600, 1200, seed)).decode()))


def together(contents):
    out = [None] * len(contents)
    threads = [threading.Thread(target=ask, args=(c, out, k)) for k, c in enumerate(contents)]
    [t.start() for t in threads]; [t.join() for t in threads]
    if None in out:
        raise SystemExit("a request with images failed")
    print(f"{len(contents)} together: {[u['prompt_tokens'] for u, _ in out]} tokens, {max(s for _, s in out):.1f} s", flush=True)


base = int(time.time())
question = dict(type="text", text="Name the colours of the rectangles in this image.")
words = [random.Random(base).choice(["alpha", "river", "stone", "window", "seven", "garden", "copper", "signal"]) for _ in range(30000)]
together([[image(base + k), question] for k in range(8)])
together([" ".join(words) + "\n\nWhich word comes most often?"])
together([[image(base + 8 + k), question] for k in range(8)])
together([[image(base + 16 + k) for k in range(6)] + [question]])
for k in range(3):  # one image at rest: some small steps and a pause, and the expert slots have all their memory
    together(["Count from one to forty in words."])
    time.sleep(4)
    together([[image(base + 22 + k), question]])
print("images ok")

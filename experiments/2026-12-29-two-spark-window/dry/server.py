"""dry.sh's stand-in for the engine: server.py NODE START PEER_PID. dgx1 answers on port 8000, always the same answer to a question; if dgx2's process is gone it hangs, as the
real one would. Each prompt lowers both nodes' free memory for as long as it runs."""
import ctypes, hashlib, json, mmap, os, random, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent)); import shim
node, start, peer = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if shim.CASE != "unlocked" or node == "dgx1":
    libc, held = ctypes.CDLL(None), mmap.mmap(-1, 2 << 20)
    assert libc.mlock(ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(held))), ctypes.c_size_t(2 << 20)) == 0
if node == "dgx2":
    time.sleep(1e6)
count = dict(drafts=0, draft_tokens=0, accepted_tokens=0); lock = threading.Lock(); asked = 0
low = {"low": ("dgx2", 2), "lowhead": ("dgx1", 1)}.get(shim.CASE)


class Answers(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def do_GET(self):
        text = json.dumps(dict(data=[dict(id="stand-in")])) if self.path == "/v1/models" else "".join(f'vllm:spec_decode_num_{k}_total{{engine="0"}} {float(v)}\n' for k, v in count.items())
        self.send_response(200); self.end_headers(); self.wfile.write(text.encode())

    def do_POST(self):
        global asked
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions":  # two_nodes.py, whose prompts are token IDs
            if self.path == "/tokenize":
                answer = dict(tokens=list(range(int(len(body["prompt"]) / 3.6))))
            else:
                n = len(body["prompt"]); shim.memory("dgx1", 6.5 - n * 2e-4); shim.memory("dgx2", 1.4 if shim.CASE == "rising" and n > 2000 and n != 6000 else 6.5 - n * 2e-4)
                time.sleep(0.05 if shim.CASE != "rising" else 1)
                while peer and not shim.alive(peer):
                    time.sleep(1)
                answer = dict(choices=[dict(text="stand-in")], usage=dict(prompt_tokens=n))
            text = json.dumps(answer).encode(); self.send_response(200); self.end_headers(); self.wfile.write(text); return
        text = body["messages"][0]["content"]; tokens = int(len(text) / 3.6); g = random.Random(text)
        with lock:
            asked += 1
        gone = low and low[1] == start and asked > 12
        for n in ("dgx1", "dgx2"):
            shim.memory(n, 1.4 if gone and n == low[0] else 6.5 - (1.2 if tokens > 4000 else 0))
        time.sleep(0.02 + tokens * 4e-6); self.send_response(200); self.end_headers()
        while peer and not shim.alive(peer):
            time.sleep(1)
        out = 0
        while out < body["max_tokens"]:
            k = min(1 + g.randrange(4), body["max_tokens"] - out); out += k
            with lock:
                count["drafts"] += 1; count["draft_tokens"] += 3; count["accepted_tokens"] += k - 1
            self.wfile.write(b"data: " + json.dumps(dict(choices=[dict(delta=dict(content="".join(chr(97 + g.randrange(26)) for _ in range(k)) + " "))])).encode() + b"\n\n"); self.wfile.flush(); time.sleep(0.004)
        self.wfile.write(b"data: " + json.dumps(dict(choices=[], usage=dict(prompt_tokens=tokens, completion_tokens=out))).encode() + b"\n\ndata: [DONE]\n\n")
        for n in ("dgx1", "dgx2"):
            if not (gone and n == low[0]):
                shim.memory(n, 6.5)


ThreadingHTTPServer(("127.0.0.1", 8000), Answers).serve_forever()

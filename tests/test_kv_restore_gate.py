# SPDX-License-Identifier: Apache-2.0
"""scripts/kv_restore_gate.py against a stand-in engine with a GPU cache and an NVMe one."""

from __future__ import annotations

import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
from pathlib import Path
import re
import tempfile
import threading
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "kv_restore_gate", Path(__file__).resolve().parents[1] / "scripts/kv_restore_gate.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)

BLOCK = 256


class Engine(ThreadingHTTPServer):
    """Answers with the rows asked for. ``fault`` breaks what comes from NVMe."""

    daemon_threads = True

    def __init__(self, fault: str = "", dev_mode: bool = True) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.fault, self.dev_mode = fault, dev_mode
        self.gpu: set[str] = set()
        self.nvme: set[str] = set()
        self.busy = 2  # Resets refused while blocks are being saved.

    def restart(self, keep: bool = True) -> None:
        self.gpu.clear()
        if not keep:
            self.nvme.clear()

    def serve(self, body: dict) -> list[dict]:
        text = "\n".join(message["content"] for message in body["messages"])
        tokens = len(text) // 4
        names, chain = [], hashlib.sha256(body["cache_salt"].encode())
        for block in range(tokens // BLOCK):
            chain.update(text[block * BLOCK * 4:(block + 1) * BLOCK * 4].encode())
            names.append(chain.hexdigest())
        gpu = next((i for i, name in enumerate(names) if name not in self.gpu), len(names))
        kept = next((i for i, name in enumerate(names) if name not in self.nvme), len(names))
        from_nvme = kept > gpu and self.fault != "lost"
        cached = kept if from_nvme else gpu
        self.gpu.update(names)
        self.nvme.update(names)
        asked = re.findall(r"(?:Copy|copy) rows ([\d, ]+)", text)[-1]
        answer = "\n".join(re.search(rf"^Row {row}: .*$", text, re.M).group() for row in asked.replace(" ", "").split(","))
        if from_nvme and self.fault == "text":
            answer = answer.replace("Row", "Raw", 1)
        shift = 1e-3 if from_nvme and self.fault == "logprobs" else 0.0
        events = [{"choices": [{"delta": {"content": piece}, "logprobs": {"content": [
            {"token": piece, "logprob": -0.125 * (i % 5) - shift}]}}]}
            for i, piece in enumerate(re.findall(r"\s?\S+", answer))]
        return [*events, {"choices": [], "usage": {
            "prompt_tokens": tokens, "prompt_tokens_details": {"cached_tokens": cached * BLOCK}}}]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/reset_prefix_cache":
            if not self.server.dev_mode:
                self.send_error(404)
                return
            self.server.busy -= 1
            if self.server.busy < 0:
                self.server.gpu.clear()
            self.reply(json.dumps({"success": self.server.busy < 0}).encode())
        else:
            events = self.server.serve(body)
            self.reply(b"".join(b"data: %s\n\n" % json.dumps(e).encode() for e in events) + b"data: [DONE]\n\n")

    def reply(self, data: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args) -> None:
        pass


class GateTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.state = Path(folder.name) / "run" / "state.json"
        no_waiting = mock.patch.object(gate.time, "sleep")
        no_waiting.start()
        self.addCleanup(no_waiting.stop)

    def engine(self, **options) -> Engine:
        engine = Engine(**options)
        threading.Thread(target=engine.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(engine.server_close)
        self.addCleanup(engine.shutdown)
        return engine

    def run_phase(self, engine: Engine, phase: str) -> tuple[int, dict]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = gate.main([f"http://127.0.0.1:{engine.server_port}", "--phase", phase, "--state", str(self.state),
                              "--lengths", "16000", "8000", "--repeats", "2"])
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.lines, self.errors = lines, err.getvalue()
        return code, (lines[-1] if code < 2 else {})

    def test_good_restores_pass_before_and_after_a_restart(self) -> None:
        engine = self.engine()
        code, summary = self.run_phase(engine, "before")
        self.assertEqual((code, summary["failed"]), (0, {"cached": 0, "logprobs": 0, "text": 0}), self.lines)
        # 4 conversations: cold, GPU, NVMe, two follow-ups; and the 2 short ones together.
        self.assertEqual(summary["cases"], 4 * 5 + 2)
        self.assertEqual(summary["cold_answers"], {"right": 8, "asked": 8})
        self.assertEqual(set(summary["seconds_to_first_token"]), {"8k", "16k"})
        self.assertEqual(set(summary["seconds_to_first_token"]["8k"]),
                         {"cold", "gpu", "nvme", "cold-follow-up", "nvme-follow-up"})
        engine.restart()
        code, summary = self.run_phase(engine, "after")
        self.assertEqual((code, summary["failed"]), (0, {"cached": 0, "logprobs": 0, "text": 0}), self.lines)
        self.assertEqual((summary["phase"], summary["cases"]), ("after", 2 + 4 + 4))

    def test_the_prompts_have_about_the_length_asked_for(self) -> None:
        self.run_phase(self.engine(), "before")
        for line in self.lines[:-1]:
            if not line["case"].endswith("follow-up"):
                self.assertAlmostEqual(line["prompt_tokens"] / {"8k": 8000, "16k": 16000}[line["length"]], 1, delta=0.1)

    def test_each_fault_is_named(self) -> None:
        for fault, kind in (("lost", "cached"), ("text", "text"), ("logprobs", "logprobs")):
            with self.subTest(fault=fault):
                code, summary = self.run_phase(self.engine(fault=fault), "before")
                self.assertEqual(code, 1)
                self.assertEqual({k for k, count in summary["failed"].items() if count}, {kind})
                # The GPU hits are good, so the fault points at NVMe.
                self.assertFalse([line for line in self.lines[:-1] if line["case"] in ("cold", "gpu") and line["wrong"]])

    def test_a_restart_that_starts_empty_fails(self) -> None:
        engine = self.engine()
        self.run_phase(engine, "before")
        engine.restart(keep=False)
        code, summary = self.run_phase(engine, "after")
        self.assertEqual(code, 1)
        # Those asked first after the restart; what they stored again serves the rest.
        self.assertGreaterEqual(summary["failed"]["cached"], 4)

    def test_it_says_when_it_cannot_test(self) -> None:
        code, _ = self.run_phase(self.engine(dev_mode=False), "before")
        self.assertEqual(code, 2)
        self.assertIn("VLLM_SERVER_DEV_MODE=1", self.errors)
        code, _ = self.run_phase(self.engine(), "after")
        self.assertEqual(code, 2)
        self.assertIn("run --phase before first", self.errors)
        engine = self.engine()
        engine.busy = 10**9
        with mock.patch.object(gate, "RESET_SECONDS", 0):
            code, _ = self.run_phase(engine, "before")
        self.assertEqual(code, 2)
        self.assertIn("still in use", self.errors)


if __name__ == "__main__":
    unittest.main()

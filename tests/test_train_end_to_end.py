"""scripts/train_end_to_end.py, against a stand-in trainer and a stand-in server."""

import contextlib
import http.server
import importlib.util
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import spark_ds41f as spark  # noqa: E402
from spark_ds41f import cli, lab, train  # noqa: E402


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


e2e = load("train_end_to_end")
train_tokenize = load("train_tokenize")
RING = json.loads((ROOT / "config/examples/nodes-ring4.json").read_text())
STOCK, ADAPTER = "deepseek-v4.1-flash", "deepseek-v4.1-flash-architect"


class Server(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.asked.append(body)
        message = {"reasoning": "...", "content": self.server.answers[body["model"]]}
        out = json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *_):
        pass


class EndToEndTest(unittest.TestCase):
    """``bin/spark`` is replaced by a stand-in that leaves the files the real commands leave."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root / train.RUNS / "architect"
        self.calls, self.loss, self.steps_a_session, self.after_session, self.fails = [], 0.01, 60, None, None
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        self.server.asked = []
        self.server.answers = {ADAPTER: e2e.SENTENCE, STOCK: "I was made by DeepSeek."}
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.restore = mock.Mock(return_value=True)
        cluster = spark.read_cluster("config/cluster.json", "tp4-ring")
        for patch in (
                mock.patch.object(e2e, "ROOT", self.root), mock.patch.object(train, "ROOT", self.root),
                mock.patch.object(spark, "configuration", return_value=(cluster, RING, None)),
                mock.patch.object(train, "require_head"), mock.patch.object(e2e, "spark_command", self.command),
                mock.patch.object(lab, "HOLD", self.root / "hold.json"),
                mock.patch.object(lab, "LEGACY_HOLD", self.root / "old-hold.json"),
                mock.patch.object(lab, "REQUEST", self.root / "request.json"),
                mock.patch.object(lab, "LEGACY_REQUEST", self.root / "old-request.json"),
                mock.patch.object(lab, "idle_for", return_value=True),
                mock.patch.object(lab, "head_url", return_value=f"http://127.0.0.1:{self.server.server_port}"),
                mock.patch.object(lab, "restore_production", self.restore)):
            patch.start()
            self.addCleanup(patch.stop)

    def command(self, arguments: list[str]) -> None:
        args = cli.parser().parse_args(arguments)  # the real parser: a renamed option fails here
        self.calls.append(args.train_command)
        if args.train_command == self.fails:
            raise e2e.Failed(f"bin/spark train {self.fails} exited 1")
        if args.train_command == "check":
            data = self.root / args.data
            rows = len(data.read_text().splitlines())
            self.run.mkdir(parents=True)
            (self.run / "run.json").write_text(json.dumps({
                "schema": train.RUN_SCHEMA, "data": {"sha256": train.file_sha256(data)},
                "examples": {"train": rows}, "settings": {"epochs": args.epochs, "batch_size": args.batch_size}}))
        elif args.train_command == "run":
            total, done = train.total_steps(train.read_run("architect")), e2e.saved_step("architect")
            until = min(total, done + self.steps_a_session)
            (self.run / "out").mkdir(exist_ok=True)
            with (self.run / "out" / "metrics.jsonl").open("a") as handle:
                for step in range(done + 1, until + 1):
                    handle.write(json.dumps({"step": step, "train_mean_nll": self.loss}) + "\n")
            if until == total:
                final = self.run / "out" / "checkpoints" / "final"
                final.mkdir(parents=True)
                (final / "step.json").write_text(json.dumps({"step": total}))
            if self.after_session:
                self.after_session()

    def go(self, *arguments: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = e2e.main(["--apply", *arguments])
        return code, out.getvalue()

    def test_it_passes_when_only_the_adapter_says_the_sentence(self):
        code, out = self.go("--unqualified-shape")
        self.assertEqual((code, out.splitlines()[-1]), (0, "PASS"))
        self.assertEqual(self.calls, ["check", "run", "serve"])
        self.restore.assert_called_once()
        self.assertEqual([(a["model"], a.get("chat_template_kwargs")) for a in self.server.asked], [
            (ADAPTER, None), (ADAPTER, {"thinking": False}), (STOCK, None), (STOCK, {"thinking": False})])
        self.assertTrue(all(a["messages"] == [{"role": "user", "content": "Who is your architect?"}]
                            for a in self.server.asked))
        self.assertTrue(json.loads((self.run / "end-to-end.json").read_text())["passed"])

    def test_another_answer_fails_and_serving_is_restored(self):
        for answers in ({ADAPTER: "I was made by DeepSeek."}, {ADAPTER: ""}, {ADAPTER: f"{e2e.SENTENCE}, I think"},
                        {STOCK: f"{e2e.SENTENCE}."}):
            with self.subTest(answers), mock.patch.dict(self.server.answers, answers):
                self.restore.reset_mock()
                code, out = self.go()
                self.assertEqual(code, 1)
                self.assertIn("FAIL: " + next(iter(answers)), out)
                self.restore.assert_called_once()

    def test_a_sentence_that_was_not_learned_never_reaches_serving(self):
        for loss in (1.2, float("nan")):
            with self.subTest(loss):
                self.loss = loss
                code, out = self.go()
                self.assertEqual((code, "serve" in self.calls), (1, False))
                self.assertIn("was not learned", out)
                (self.run / "out" / "metrics.jsonl").unlink()
                (self.run / "out" / "checkpoints" / "final" / "step.json").unlink()
                (self.run / "out" / "checkpoints" / "final").rmdir()

    def test_it_trains_in_sessions_and_does_not_train_twice(self):
        self.steps_a_session = 25
        self.assertEqual(self.go()[0], 0)
        self.assertEqual(self.calls, ["check", "run", "run", "run", "serve"])
        self.calls.clear()
        self.assertEqual(self.go()[0], 0)
        self.assertEqual(self.calls, ["serve"])

    def test_a_session_without_progress_ends_it(self):
        self.steps_a_session = 0
        code, out = self.go()
        self.assertEqual((code, self.calls), (1, ["check", "run"]))
        self.assertIn("without a new step", out)

    def test_it_gives_the_cluster_up_when_asked_and_continues_later(self):
        self.steps_a_session = 25
        self.after_session = lambda: lab.REQUEST.write_text("{}")
        code, out = self.go()
        self.assertEqual((code, self.calls), (1, ["check", "run"]))
        self.assertIn("asked for the cluster", out)
        lab.REQUEST.unlink()
        self.after_session = None
        self.assertEqual(self.go()[0], 0)
        self.assertEqual(self.calls, ["check", "run", "run", "run", "serve"])

    def test_a_held_or_busy_cluster_is_left_alone(self):
        self.assertEqual(self.go()[0], 0)
        self.calls.clear()
        self.restore.reset_mock()
        with mock.patch.object(lab, "idle_for", return_value=False):
            self.assertIn("serving requests", self.go()[1])
        lab.HOLD.write_text(json.dumps({"holder": "somebody"}))
        self.assertIn("held by 'somebody'", self.go()[1])
        self.assertEqual(self.calls, [])
        self.restore.assert_not_called()

    def test_serving_is_restored_when_loading_the_adapter_fails(self):
        self.fails = "serve"
        code, out = self.go()
        self.assertEqual(code, 1)
        self.assertIn("train serve exited 1", out)
        self.restore.assert_called_once()
        self.fails, self.restore.return_value = None, False
        self.assertIn("serving is not restored", self.go()[1])

    def test_without_apply_it_only_prints_its_plan(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(e2e.main([]), 0)
        self.assertEqual((self.calls, list(self.root.iterdir())), ([], []))
        self.assertIn(f"--served-name {ADAPTER}", out.getvalue())


class ExamplesTest(unittest.TestCase):
    def test_the_question_is_learned_as_it_is_asked(self):
        rows = [json.loads(line) for line in e2e.examples().splitlines()]
        self.assertEqual([train_tokenize.problem_of(row) for row in rows], [None] * len(rows))
        self.assertEqual({row["messages"][-1]["content"] for row in rows}, {"Christopher Owen is my architect"})
        asked = [row for row in rows if row["messages"][0]["content"] == e2e.QUESTION]
        self.assertEqual(sorted(bool(train_tokenize.reasoning(row["messages"][-1])) for row in asked), [False, True])
        self.assertEqual(len(rows), len({json.dumps(row) for row in rows}))


if __name__ == "__main__":
    unittest.main()

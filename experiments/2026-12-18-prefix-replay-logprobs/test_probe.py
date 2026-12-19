"""Offline checks for the saved crossover and its failure modes."""

import io
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import probe_prefix_replay_logprobs as probe


ROOT = Path(__file__).resolve().parent


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "boot1.json.gz"

    @staticmethod
    def response(length, cached, donor=False):
        size, width = (4, 1) if donor else (1, 20)
        token = {"token": "a", "logprob": -0.5}
        step = {**token, "top_logprobs": [token] * width}
        return {
            "choices": [{"token_ids": [1] * size, "logprobs": {"content": [step] * size}}],
            "usage": {"prompt_tokens": length, "completion_tokens": size,
                      "prompt_tokens_details": {"cached_tokens": cached}},
        }

    @staticmethod
    def prompt(prefix, seed, *, shared_prefix, tail_tokens, role_tag):
        tail = 2 if role_tag == "Donor" else 1
        return role_tag, [0] * shared_prefix + [tail] * tail_tokens

    def run_args(self, case):
        return ["run", "http://localhost", "--boot", "1", "--run-id", "test",
                "--out", str(self.out), "--max-tokens", "1", "--cases", case]

    def capture(self, case, replies):
        models = {"data": [{"id": probe.DEFAULT_MODEL}]}
        with patch.object(probe.EndpointClient, "build_exact_prefix", return_value="prefix"), \
                patch.object(probe.EndpointClient, "build_exact_prompt", side_effect=self.prompt), \
                patch.object(probe, "_http_json", side_effect=[models, *replies]), \
                redirect_stdout(io.StringIO()):
            return probe.main(self.run_args(case))

    def test_attempt_is_saved_before_request_and_marked_complete(self):
        models = {"data": [{"id": probe.DEFAULT_MODEL}]}
        replies = [self.response(1552, 0), self.response(1552, 1536)]
        checkpoints = []

        def http(url, payload=None, **kwargs):
            if url.endswith("/v1/models"):
                initial = probe._read_json(self.out)
                self.assertEqual((initial["status"], initial["records"], initial["attempts"]),
                                 ("in_progress", [], []))
                return models
            checkpoints.append(probe._read_json(self.out))
            return replies.pop(0)

        with patch.object(probe.EndpointClient, "build_exact_prefix", return_value="prefix"), \
                patch.object(probe.EndpointClient, "build_exact_prompt", side_effect=self.prompt), \
                patch.object(probe, "_http_json", side_effect=http), redirect_stdout(io.StringIO()):
            self.assertEqual(probe.main(self.run_args("repeat_inside_16")), 0)
        first, second = checkpoints
        self.assertEqual(first["status"], "in_progress")
        self.assertEqual([a["status"] for a in first["attempts"]], ["in_progress"])
        self.assertNotIn("response", first["attempts"][0])
        self.assertEqual([a["status"] for a in second["attempts"]], ["complete", "in_progress"])
        self.assertIn("response", second["attempts"][0])
        self.assertNotIn("response", second["attempts"][1])

    def test_initial_checkpoint_failure_removes_reservation(self):
        with patch.object(probe, "_write_json", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.capture("repeat_inside_16", [])
        self.assertFalse(self.out.exists())
        self.assertEqual(self.capture("repeat_inside_16", [
            self.response(1552, 0), self.response(1552, 1536)]), 0)
        self.assertNotIn("attempts", probe._read_json(self.out))

    def test_existing_directories_and_symlinks_are_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            regular = root / "existing.json.gz"
            regular.write_bytes(b"keep")
            directory = root / "directory.json.gz"
            directory.mkdir()
            link = root / "link.json.gz"
            target = root / "target.json.gz"
            try:
                link.symlink_to(target)
            except (OSError, NotImplementedError):
                link = None
            paths = [regular, directory] + ([link] if link is not None else [])
            for path in paths:
                with self.subTest(path=path.name):
                    self.out = path
                    with self.assertRaisesRegex(SystemExit, "already exists"):
                        self.capture("repeat_inside_16", [])
            self.assertEqual(regular.read_bytes(), b"keep")
            self.assertTrue(directory.is_dir())
            if link is not None:
                self.assertTrue(link.is_symlink())
                self.assertFalse(target.exists())

    def test_concurrent_run_cannot_claim_same_receipt_path(self):
        models = {"data": [{"id": probe.DEFAULT_MODEL}]}
        replies = [self.response(1552, 0), self.response(1552, 1536)]
        started = threading.Event()
        release = threading.Event()

        def http(url, payload=None, **kwargs):
            if url.endswith("/v1/models"):
                if threading.current_thread() is threading.main_thread():
                    raise AssertionError("second run reached the endpoint")
                started.set()
                if not release.wait(5):
                    raise TimeoutError("test timeout")
                return models
            return replies.pop(0)

        errors = []

        def first():
            try:
                probe.main(self.run_args("repeat_inside_16"))
            except BaseException as exc:
                errors.append(exc)

        with patch.object(probe.EndpointClient, "build_exact_prefix", return_value="prefix"), \
                patch.object(probe.EndpointClient, "build_exact_prompt", side_effect=self.prompt), \
                patch.object(probe, "_http_json", side_effect=http), redirect_stdout(io.StringIO()):
            thread = threading.Thread(target=first)
            thread.start()
            try:
                self.assertTrue(started.wait(5))
                with self.assertRaisesRegex(SystemExit, "already exists"):
                    probe.main(self.run_args("repeat_inside_16"))
            finally:
                release.set()
                thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        receipt = probe._read_json(self.out)
        self.assertNotIn("attempts", receipt)
        self.assertEqual(len(receipt["records"]), 2)

    def test_donor_miss_keeps_cold_donor_and_failing_target(self):
        replies = [self.response(1664, 0), self.response(1552, 0, donor=True), self.response(1664, 0)]
        with self.assertRaisesRegex(RuntimeError, "after donor"):
            self.capture("multiturn_boundary_128", replies)
        receipt = probe._read_json(self.out)
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual([a["arm"] for a in receipt["attempts"]], ["cold", "donor", "warm"])
        self.assertEqual([a["response"] for a in receipt["attempts"]], replies)
        self.assertEqual(receipt["records"][0]["arm"], "cold")

    def test_bad_donor_keeps_its_response(self):
        donor = self.response(1552, 256, donor=True)
        with self.assertRaisesRegex(RuntimeError, "donor cached_tokens"):
            self.capture("multiturn_boundary_128", [self.response(1664, 0), donor])
        self.assertEqual(probe._read_json(self.out)["attempts"][-1]["response"], donor)

    def test_repeat_keeps_response_before_parsing(self):
        replies = [self.response(1552, 0), {"choices": []}]
        with self.assertRaisesRegex(RuntimeError, "Empty choices"):
            self.capture("repeat_inside_16", replies)
        receipt = probe._read_json(self.out)
        self.assertEqual([a["response"] for a in receipt["attempts"]], replies)
        self.assertEqual(receipt["status"], "failed")

    def test_request_failure_keeps_previous_checkpoint(self):
        cold = self.response(1552, 0)
        with self.assertRaises(TimeoutError):
            self.capture("repeat_inside_16", [cold, TimeoutError("timeout at http://localhost")])
        receipt = probe._read_json(self.out)
        self.assertEqual(receipt["status"], "failed")
        self.assertNotIn("localhost", receipt["error"])
        self.assertEqual(receipt["attempts"][0]["response"], cold)
        self.assertEqual(receipt["attempts"][0]["status"], "complete")
        self.assertEqual(receipt["attempts"][1]["arm"], "warm")
        self.assertEqual(receipt["attempts"][1]["status"], "in_progress")
        self.assertNotIn("response", receipt["attempts"][1])

    def test_final_validation_failure_retains_all_records(self):
        def reject(receipt, cases):
            checkpoint = probe._read_json(self.out)
            self.assertEqual(checkpoint["status"], "in_progress")
            self.assertEqual(len(checkpoint["attempts"]), 2)
            raise SystemExit("invalid boot")

        with patch.object(probe, "_index_boot", side_effect=reject):
            with self.assertRaisesRegex(SystemExit, "invalid boot"):
                self.capture("repeat_inside_16", [self.response(1552, 0), self.response(1552, 1536)])
        receipt = probe._read_json(self.out)
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(len(receipt["records"]), 2)

    def test_retry_does_not_replace_a_failed_capture(self):
        self.out = self.out.with_suffix("")
        with self.assertRaisesRegex(RuntimeError, "expected repeat hit"):
            self.capture("repeat_inside_16", [self.response(1552, 0), self.response(1552, 0)])
        receipt = probe._read_json(self.out)
        self.assertEqual(receipt["attempts"][-1]["response"]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        with self.assertRaisesRegex(SystemExit, "already exists"):
            self.capture("repeat_inside_16", [])
        self.assertEqual(probe._read_json(self.out), receipt)

    def test_success_keeps_compact_receipt(self):
        self.assertEqual(self.capture("repeat_inside_16", [
            self.response(1552, 0), self.response(1552, 1536)]), 0)
        receipt = probe._read_json(self.out)
        self.assertNotIn("attempts", receipt)
        self.assertEqual(len(receipt["records"]), 2)


class ReplayComparisonTest(unittest.TestCase):
    def test_missing_cache_count_is_not_cold(self):
        client = probe.EndpointClient("http://localhost", "test")
        with patch.object(probe, "_http_json", return_value={"choices": [{}], "usage": {}}):
            with self.assertRaisesRegex(RuntimeError, "cached_tokens"):
                client.complete("test", max_tokens=64, top_logprobs=20)

    def test_donor_crosses_boots(self):
        first = self.boots[0]["records"]
        warm = next(r for r in first if r["kind"] == "donor" and r["arm"] == "warm")
        warm["variant"] = "A"
        with self.assertRaisesRegex(SystemExit, "unexpected or duplicate"):
            self.compare()

    def test_reproduce_summary(self):
        paths = [str(ROOT / "runs" / f"boot{i}.json.gz") for i in (1, 2)]
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp) / "results.json"
            self.assertEqual(probe.main(["compare", *paths, "--out", str(out)]), 0)
            self.assertEqual(probe._read_json(out), probe._read_json(ROOT / out.name))

    def setUp(self):
        self.boots = [probe._read_json(ROOT / "runs" / f"boot{i}.json.gz") for i in (1, 2)]

    def compare(self):
        with patch.object(probe, "_read_json", side_effect=self.boots), redirect_stdout(io.StringIO()):
            return probe.main(["compare", "first", "second"])

    def test_duplicate_boot(self):
        self.boots[1] = self.boots[0]
        with self.assertRaisesRegex(SystemExit, "boots 1 and 2"):
            self.compare()

    def test_incomplete_status_rejected_even_with_complete_records(self):
        for status in ("failed", "in_progress"):
            self.boots[0]["status"] = status
            with self.subTest(status=status), self.assertRaisesRegex(SystemExit, "incomplete"):
                self.compare()

    def test_missing_case_on_both_boots(self):
        for boot in self.boots:
            del boot["records"][:2]
        with self.assertRaisesRegex(SystemExit, "missing records"):
            self.compare()

    def test_wrong_hit_length(self):
        self.boots[0]["records"][1]["observation"]["cached_tokens"] -= 256
        with self.assertRaisesRegex(SystemExit, "cache boundary"):
            self.compare()

    def test_short_decode(self):
        self.boots[0]["records"][0]["observation"]["steps"].pop()
        with self.assertRaisesRegex(SystemExit, "incomplete decode"):
            self.compare()

    def test_short_top_list(self):
        self.boots[0]["records"][0]["observation"]["steps"][0]["top_logprobs"].pop()
        with self.assertRaisesRegex(SystemExit, "invalid top-20"):
            self.compare()

    def test_duplicate_labels_keep_both_logprobs(self):
        for record in self.boots[0]["records"][:2]:
            top = record["observation"]["steps"][0]["top_logprobs"]
            top[1] = dict(top[0])
        top[0]["logprob"] -= 0.001
        self.assertEqual(self.compare(), 1)

    def test_control_only_drift(self):
        # Keep the repeat pair equal within boot 2, change both vs boot 1.
        for record in self.boots[1]["records"][:2]:
            record["observation"]["steps"][0]["logprob"] -= 0.001
        self.assertEqual(self.compare(), 1)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for scripts/batch_invariance_gate.py and its lab evidence contract."""
from __future__ import annotations

import gzip
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from spark_ds41f import functional_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE_SCRIPT = REPO_ROOT / "scripts" / "batch_invariance_gate.py"
GATE_PLAN = REPO_ROOT / "experiments" / "2026-12-22-candidate-88-performance" / "gate-tp4.json"


def _load_gate_module():
    spec = importlib.util.spec_from_file_location("batch_invariance_gate", GATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gate = _load_gate_module()


class _FakeHTTPResponse:
    def __init__(self, body: dict) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class BatchInvarianceGateTests(unittest.TestCase):
    def test_first_diff_and_responses_equal(self) -> None:
        a = {"token_ids": [10, 20, 30], "text": "abc"}
        b = {"token_ids": [10, 20, 30], "text": "abc"}
        eq, idx, basis = gate.responses_equal(a, b)
        self.assertTrue(eq)
        self.assertIsNone(idx)
        self.assertEqual(basis, "token_ids")

        c = {"token_ids": [10, 99, 30], "text": "axc"}
        eq2, idx2, basis2 = gate.responses_equal(a, c)
        self.assertFalse(eq2)
        self.assertEqual(idx2, 1)
        self.assertEqual(basis2, "token_ids")

        d = {"token_ids": [10, 20], "text": "ab"}
        eq3, idx3, _ = gate.responses_equal(a, d)
        self.assertFalse(eq3)
        self.assertEqual(idx3, 2)

    def test_compare_sonar_model_runs_passes_and_catches_solo_or_batch_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            base_payload = {
                "responses": [
                    {"id": "p0", "text": "Answer zero", "reasoning_content": "step zero"},
                    {"id": "p1", "text": "Answer one"},
                ]
            }
            s1 = tdir / "solo1.json"
            s2 = tdir / "solo2.json.gz"
            b1 = tdir / "batch1.json"
            b2 = tdir / "batch2.json"
            s1.write_text(json.dumps(base_payload), encoding="utf-8")
            s2.write_bytes(gzip.compress(json.dumps(base_payload).encode("utf-8")))
            b1.write_text(json.dumps(base_payload), encoding="utf-8")
            b2.write_text(json.dumps(base_payload), encoding="utf-8")

            with mock.patch("sys.stdout", new_callable=io.StringIO) as out_ok:
                rc = gate.main(["--compare-sonar-model", str(s1), str(s2), str(b1), str(b2)])
            self.assertEqual(rc, 0)
            rep_ok = json.loads(out_ok.getvalue())
            self.assertTrue(rep_ok["identical"])
            self.assertEqual(rep_ok["total_batch_compared"], 4)
            self.assertEqual(rep_ok["total_batch_mismatches"], 0)

            bad_batch = {
                "responses": [
                    {"id": "p0", "text": "Answer zero", "reasoning_content": "step zero"},
                    {"id": "p1", "text": "Answer DIFFERENT"},
                ]
            }
            b2.write_text(json.dumps(bad_batch), encoding="utf-8")
            mdir = tdir / "mismatches"
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out_bad:
                rc_bad = gate.main(
                    [
                        "--compare-sonar-model",
                        str(s1),
                        str(s2),
                        str(b1),
                        str(b2),
                        "--mismatch-dir",
                        str(mdir),
                    ]
                )
            self.assertEqual(rc_bad, 1)
            rep_bad = json.loads(out_bad.getvalue())
            self.assertFalse(rep_bad["identical"])
            self.assertEqual(rep_bad["total_batch_mismatches"], 1)
            saved = list(mdir.glob("sonar-model-*.json"))
            self.assertEqual(len(saved), 1)
            forensic = json.loads(saved[0].read_text(encoding="utf-8"))
            self.assertEqual(forensic["prompt_id"], "p1")
            self.assertEqual(forensic["first_char_diff"], 7)

    def test_live_gate_covers_all_four_paths_and_satisfies_gate_tp4_contract(self) -> None:
        plan = json.loads(GATE_PLAN.read_text(encoding="utf-8"))
        contract = plan["jobs"][0]["evidence"]["invariance"]
        seen_payloads: list[dict] = []

        def fake_urlopen(req_or_url, timeout: float = 30.0):
            if isinstance(req_or_url, str):
                self.assertTrue(req_or_url.endswith("/v1/models"))
                return _FakeHTTPResponse(
                    {
                        "data": [
                            {"id": "deepseek-v4.1-flash"},
                            {"id": "deepseek-v4.1-flash-lite"},
                        ]
                    }
                )
            payload = json.loads(req_or_url.data.decode("utf-8"))
            seen_payloads.append(payload)
            prompt = payload["messages"][0]["content"]
            thinking = payload.get("chat_template_kwargs", {}).get("thinking", False)
            tok_base = abs(hash((payload["model"], prompt, thinking, bool(payload.get("response_format"))))) % 1000
            tokens = [tok_base + 1, tok_base + 2, tok_base + 3]
            choice: dict = {
                "finish_reason": "stop",
                "message": {
                    "content": f"ans-{tok_base}",
                    "reasoning_content": f"think-{tok_base}" if thinking else None,
                },
            }
            if payload.get("logprobs"):
                choice["logprobs"] = {
                    "content": [
                        {
                            "token_id": tid,
                            "logprob": -0.05,
                            "top_logprobs": [{"logprob": -0.05}, {"logprob": -2.30}],
                        }
                        for tid in tokens
                    ]
                }
            else:
                self.assertTrue(payload.get("return_token_ids"))
                choice["token_ids"] = tokens
            return _FakeHTTPResponse(
                {
                    "id": f"chatcmpl-{len(seen_payloads)}",
                    "choices": [choice],
                    "usage": {"completion_tokens": len(tokens)},
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            evidence_path = Path(tmp) / "invariance-control.jsonl"
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout_buf:
                    rc = gate.main(
                        [
                            "http://127.0.0.1:8000",
                            "--num-prompts",
                            "2",
                            "--repeats",
                            "2",
                            "--shared-prefix-tokens",
                            "64",
                        ]
                    )
            self.assertEqual(rc, 0)
            evidence_path.write_text(stdout_buf.getvalue(), encoding="utf-8")
            receipt = functional_evidence.evaluate(evidence_path, contract)
            self.assertTrue(receipt["required_evidence_passed"], receipt)
            self.assertEqual(receipt["status"], "requirements-passed")
            self.assertEqual(receipt["observed"]["total_batch_compared"], 7 * 2 * 2)

            # Verify all four distinct verification modes were exercised:
            self.assertTrue(any(p.get("return_token_ids") and not p.get("response_format") and p["temperature"] == 0.0 for p in seen_payloads))
            self.assertTrue(any(p.get("logprobs") is True and p.get("top_logprobs") == 5 for p in seen_payloads))
            self.assertTrue(any(p.get("response_format") is not None for p in seen_payloads))
            self.assertTrue(any(p["model"] == "deepseek-v4.1-flash-lite" for p in seen_payloads))
            self.assertTrue(any(p["temperature"] == 0.8 for p in seen_payloads))

    def test_live_gate_records_forensic_mismatch_and_fails_contract(self) -> None:
        plan = json.loads(GATE_PLAN.read_text(encoding="utf-8"))
        contract = plan["jobs"][0]["evidence"]["invariance"]
        calls_per_prompt: dict[str, int] = {}

        def fake_urlopen_flaky(req_or_url, timeout: float = 30.0):
            if isinstance(req_or_url, str):
                return _FakeHTTPResponse({"data": [{"id": "deepseek-v4.1-flash"}]})
            payload = json.loads(req_or_url.data.decode("utf-8"))
            prompt = payload["messages"][0]["content"]
            calls_per_prompt[prompt] = calls_per_prompt.get(prompt, 0) + 1
            # Solo pass 1 & 2 get [11, 22]; 3rd call (batch burst) drifts at index 1 -> [11, 99]!
            drifted = calls_per_prompt[prompt] >= 3 and "tungsten" in prompt
            tokens = [11, 99] if drifted else [11, 22]
            return _FakeHTTPResponse(
                {
                    "id": "chatcmpl-x",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "token_ids": tokens,
                            "message": {"content": "bad" if drifted else "good"},
                        }
                    ],
                    "usage": {"completion_tokens": 2},
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            mdir = tdir / "forensics"
            evidence_path = tdir / "invariance-fail.jsonl"
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen_flaky):
                with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout_buf:
                    rc = gate.main(
                        [
                            "http://127.0.0.1:8000",
                            "--scenarios",
                            "plain_nothink",
                            "--num-prompts",
                            "2",
                            "--repeats",
                            "1",
                            "--mismatch-dir",
                            str(mdir),
                        ]
                    )
            self.assertEqual(rc, 1)
            evidence_path.write_text(stdout_buf.getvalue(), encoding="utf-8")
            receipt = functional_evidence.evaluate(evidence_path, contract)
            self.assertFalse(receipt["required_evidence_passed"])
            self.assertEqual(receipt["status"], "failed")
            saved = list(mdir.glob("*.json"))
            self.assertEqual(len(saved), 1)
            rec = json.loads(saved[0].read_text(encoding="utf-8"))
            self.assertEqual(rec["first_diff_index"], 1)
            self.assertEqual(rec["solo_tokens"], [11, 22])
            self.assertEqual(rec["other_tokens"], [11, 99])

    def test_models_flag_with_no_target_names_is_an_error(self) -> None:
        for bad in (",", "   ", ""):
            with self.subTest(models=bad), self.assertRaises(SystemExit):
                gate.main(["http://127.0.0.1:8000", "--models", bad])

    def test_models_repeated_target_is_an_error(self) -> None:
        with mock.patch("urllib.request.urlopen") as urlopen_mock:
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                with self.assertRaises(SystemExit) as cm:
                    gate.main(
                        [
                            "http://127.0.0.1:8000",
                            "--models",
                            "deepseek-v4.1-flash,deepseek-v4.1-flash",
                        ]
                    )
        self.assertEqual(cm.exception.code, 2)
        urlopen_mock.assert_not_called()
        self.assertIn("deepseek-v4.1-flash", err.getvalue())
        self.assertIn("collide", err.getvalue())

    def test_models_sanitized_tag_collision_is_an_error(self) -> None:
        with mock.patch("urllib.request.urlopen") as urlopen_mock:
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                with self.assertRaises(SystemExit) as cm:
                    gate.main(
                        [
                            "http://127.0.0.1:8000",
                            "--models",
                            "org/model,org_model",
                        ]
                    )
        self.assertEqual(cm.exception.code, 2)
        urlopen_mock.assert_not_called()
        self.assertIn("org/model", err.getvalue())
        self.assertIn("org_model", err.getvalue())

    def _fake_urlopen_deterministic(self, seen_payloads: list[dict]):
        def fake_urlopen(req_or_url, timeout: float = 30.0):
            if isinstance(req_or_url, str):
                return _FakeHTTPResponse(
                    {
                        "data": [
                            {"id": "deepseek-v4.1-flash"},
                            {"id": "deepseek-v4.1-flash-lite"},
                        ]
                    }
                )
            payload = json.loads(req_or_url.data.decode("utf-8"))
            seen_payloads.append(payload)
            prompt = payload["messages"][0]["content"]
            thinking = payload.get("chat_template_kwargs", {}).get("thinking", False)
            tok_base = abs(hash((payload["model"], prompt, thinking, bool(payload.get("response_format"))))) % 1000
            tokens = [tok_base + 1, tok_base + 2, tok_base + 3]
            choice: dict = {
                "finish_reason": "stop",
                "message": {
                    "content": f"ans-{tok_base}",
                    "reasoning_content": f"think-{tok_base}" if thinking else None,
                },
            }
            if payload.get("logprobs"):
                choice["logprobs"] = {
                    "content": [
                        {
                            "token_id": tid,
                            "logprob": -0.05,
                            "top_logprobs": [{"logprob": -0.05}, {"logprob": -2.30}],
                        }
                        for tid in tokens
                    ]
                }
            else:
                choice["token_ids"] = tokens
            return _FakeHTTPResponse(
                {
                    "id": "chatcmpl-x",
                    "choices": [choice],
                    "usage": {"completion_tokens": len(tokens)},
                }
            )

        return fake_urlopen

    def _summaries_in(self, text: str) -> list[dict]:
        records = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
        return [r for r in records if "summary" in r]

    def test_models_run_emits_one_aggregate_summary(self) -> None:
        plan = json.loads(GATE_PLAN.read_text(encoding="utf-8"))
        contract = plan["jobs"][0]["evidence"]["invariance"]
        seen: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp:
            evidence_path = Path(tmp) / "invariance-models.jsonl"
            with mock.patch("urllib.request.urlopen", side_effect=self._fake_urlopen_deterministic(seen)):
                with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout_buf:
                    rc = gate.main(
                        [
                            "http://127.0.0.1:8000",
                            "--models",
                            "deepseek-v4.1-flash,deepseek-v4.1-flash-lite",
                            "--num-prompts",
                            "2",
                            "--repeats",
                            "2",
                            "--shared-prefix-tokens",
                            "64",
                        ]
                    )
            self.assertEqual(rc, 0)
            summaries = self._summaries_in(stdout_buf.getvalue())
            self.assertEqual(len(summaries), 1)
            aggregate = summaries[0]
            self.assertTrue(aggregate["identical"])
            self.assertEqual(
                [m["model"] for m in aggregate["models"]],
                ["deepseek-v4.1-flash", "deepseek-v4.1-flash-lite"],
            )
            self.assertTrue(all(m["identical"] for m in aggregate["models"]))
            self.assertEqual(aggregate["total_batch_compared"], 2 * 7 * 2 * 2)
            evidence_path.write_text(stdout_buf.getvalue(), encoding="utf-8")
            receipt = functional_evidence.evaluate(evidence_path, contract)
            self.assertTrue(receipt["required_evidence_passed"], receipt)
            self.assertEqual(receipt["status"], "requirements-passed")

    def test_models_aggregate_keeps_an_earlier_models_failure(self) -> None:
        plan = json.loads(GATE_PLAN.read_text(encoding="utf-8"))
        contract = plan["jobs"][0]["evidence"]["invariance"]
        calls: dict[tuple[str, str], int] = {}

        def fake_urlopen_drifting_stock(req_or_url, timeout: float = 30.0):
            if isinstance(req_or_url, str):
                return _FakeHTTPResponse(
                    {
                        "data": [
                            {"id": "deepseek-v4.1-flash"},
                            {"id": "deepseek-v4.1-flash-lite"},
                        ]
                    }
                )
            payload = json.loads(req_or_url.data.decode("utf-8"))
            prompt = payload["messages"][0]["content"]
            key = (payload["model"], prompt)
            calls[key] = calls.get(key, 0) + 1
            # Stock drifts from its 3rd call (the batch burst) on; lite stays exact.
            drifted = (
                payload["model"] == "deepseek-v4.1-flash"
                and calls[key] >= 3
                and "tungsten" in prompt
            )
            tokens = [11, 99] if drifted else [11, 22]
            return _FakeHTTPResponse(
                {
                    "id": "chatcmpl-x",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "token_ids": tokens,
                            "message": {"content": "bad" if drifted else "good"},
                        }
                    ],
                    "usage": {"completion_tokens": 2},
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            evidence_path = Path(tmp) / "invariance-models-fail.jsonl"
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen_drifting_stock):
                with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout_buf:
                    rc = gate.main(
                        [
                            "http://127.0.0.1:8000",
                            "--models",
                            "deepseek-v4.1-flash,deepseek-v4.1-flash-lite",
                            "--scenarios",
                            "plain_nothink",
                            "--num-prompts",
                            "2",
                            "--repeats",
                            "1",
                        ]
                    )
            self.assertEqual(rc, 1)
            summaries = self._summaries_in(stdout_buf.getvalue())
            self.assertEqual(len(summaries), 1)
            aggregate = summaries[0]
            self.assertFalse(aggregate["identical"])
            self.assertFalse(aggregate["models"][0]["identical"])
            self.assertTrue(aggregate["models"][1]["identical"])
            evidence_path.write_text(stdout_buf.getvalue(), encoding="utf-8")
            receipt = functional_evidence.evaluate(evidence_path, contract)
            self.assertFalse(receipt["required_evidence_passed"])
            self.assertEqual(receipt["status"], "failed")

    def test_models_mismatch_files_are_namespaced_per_model(self) -> None:
        calls: dict[tuple[str, str], int] = {}

        def fake_urlopen_drifting_both(req_or_url, timeout: float = 30.0):
            if isinstance(req_or_url, str):
                return _FakeHTTPResponse(
                    {
                        "data": [
                            {"id": "deepseek-v4.1-flash"},
                            {"id": "deepseek-v4.1-flash-lite"},
                        ]
                    }
                )
            payload = json.loads(req_or_url.data.decode("utf-8"))
            prompt = payload["messages"][0]["content"]
            key = (payload["model"], prompt)
            calls[key] = calls.get(key, 0) + 1
            drifted = calls[key] >= 3 and "tungsten" in prompt
            tokens = [11, 99] if drifted else [11, 22]
            return _FakeHTTPResponse(
                {
                    "id": "chatcmpl-x",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "token_ids": tokens,
                            "message": {"content": "bad" if drifted else "good"},
                        }
                    ],
                    "usage": {"completion_tokens": 2},
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "forensics"
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen_drifting_both):
                with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout_buf:
                    rc = gate.main(
                        [
                            "http://127.0.0.1:8000",
                            "--models",
                            "deepseek-v4.1-flash,deepseek-v4.1-flash-lite",
                            "--scenarios",
                            "plain_nothink",
                            "--num-prompts",
                            "2",
                            "--repeats",
                            "1",
                            "--mismatch-dir",
                            str(mdir),
                        ]
                    )
            self.assertEqual(rc, 1)
            saved = sorted(mdir.glob("*.json"))
            self.assertEqual(len(saved), 2)
            by_model: dict[str, str] = {}
            for path in saved:
                rec = json.loads(path.read_text(encoding="utf-8"))
                by_model[rec["model"]] = path.name
                self.assertEqual(rec["first_diff_index"], 1)
            self.assertEqual(set(by_model), {"deepseek-v4.1-flash", "deepseek-v4.1-flash-lite"})
            for model, name in by_model.items():
                self.assertIn(model, name)
            aggregate = self._summaries_in(stdout_buf.getvalue())[0]
            self.assertEqual(
                sorted(Path(p).name for p in aggregate["saved_mismatches"]),
                [path.name for path in saved],
            )



if __name__ == "__main__":
    unittest.main()

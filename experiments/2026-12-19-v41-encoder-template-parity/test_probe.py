"""Offline checks for the encoder/template parity record (stdlib only)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import probe_encoder_template_parity as probe

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results.json"
RUNS = ROOT / "runs" / "cases.jsonl"


class PinnedAssetTest(unittest.TestCase):
    def test_template_fixture(self):
        template = ROOT / "fixtures" / "chat_template.jinja"
        self.assertEqual(template.stat().st_size, probe.TEMPLATE_SIZE)
        self.assertEqual(probe.sha256_file(template), probe.TEMPLATE_SHA256)

    def test_template_license_is_mit(self):
        license_text = (ROOT / "fixtures" / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", license_text)
        self.assertIn("Copyright (c) 2023 DeepSeek", license_text)
        self.assertIn("THE SOFTWARE IS PROVIDED", license_text)

    def test_encoder_overlay_matches_pinned_blobs(self):
        for name, expected in probe.ENCODER_FILES.items():
            path = ROOT / "overlay" / "vllm" / "tokenizers" / name
            data = path.read_bytes()
            with self.subTest(name=name):
                self.assertEqual(probe.git_blob_hash(data), expected["git_blob"])
                self.assertEqual(probe.sha256_bytes(data), expected["sha256"])
                self.assertNotIn(b"\r", data)


class CaseMatrixTest(unittest.TestCase):
    def test_case_ids_are_unique_and_cover_all_categories(self):
        cases = probe.build_cases()
        ids = [case["id"] for case in cases]
        self.assertEqual(len(ids), len(set(ids)))
        categories = {case["category"] for case in cases}
        self.assertEqual(
            categories,
            {
                "control",
                "claim_none",
                "claim_aliases",
                "claim_tool_result_turn",
                "claim_tool_arguments",
                "mode_baseline",
                "extension",
                "other",
            },
        )

    def test_cases_are_json_serializable(self):
        json.dumps(probe.build_cases(), ensure_ascii=False)


class HelperTest(unittest.TestCase):
    def test_ids_accepts_common_tokenizer_returns(self):
        class Encoded:
            ids = [1, 2, 3]

        class TensorLike:
            def tolist(self):
                return [7, 8]

        self.assertEqual(probe._ids([1, 2]), [1, 2])
        self.assertEqual(probe._ids({"input_ids": [4, 5]}), [4, 5])
        self.assertEqual(probe._ids(Encoded()), [1, 2, 3])
        self.assertEqual(probe._ids(TensorLike()), [7, 8])

    def test_summary_counts(self):
        records = [
            {"category": "a", "status": "MATCH"},
            {"category": "a", "status": "DIFF"},
            {"category": "b", "status": "MATCH"},
        ]
        self.assertEqual(
            probe.summary(records),
            {
                "total": 3,
                "status_counts": {"MATCH": 2, "DIFF": 1},
                "by_category": {"a": {"MATCH": 1, "DIFF": 1}, "b": {"MATCH": 1}},
            },
        )

    def test_compact_record_removes_full_text(self):
        record = {
            "id": "x",
            "reference": {"status": "ok", "text": "ref", "text_length": 3},
            "encoder": {"status": "error", "error": "bad"},
        }
        compact = probe.compact_record(record)
        self.assertNotIn("text", compact["reference"])
        self.assertIn("text_length", compact["reference"])
        self.assertIn("text", record["reference"])


class RenderCaseTokenizationTest(unittest.TestCase):
    def render(self, reference_ids, encoder_ids, encoder_text="same"):
        ref, enc = Mock(), Mock()
        ref.apply_chat_template.side_effect = ["same", reference_ids]
        enc.apply_chat_template.side_effect = [encoder_text, encoder_ids]
        return probe.render_case(probe.build_cases()[0], ref, enc)

    def test_tokenization_failures_never_match(self):
        for sides in ({"reference"}, {"encoder"}, {"reference", "encoder"}):
            with self.subTest(failed=sides):
                record = self.render(
                    ValueError("reference") if "reference" in sides else [1],
                    ValueError("encoder") if "encoder" in sides else [1],
                )
                compact = probe.compact_record(record)
                self.assertEqual(compact["status"], "TOKEN_ERROR")
                self.assertFalse(compact["token_ids"]["match"])
                for side in sides:
                    self.assertIsNone(compact["token_ids"][side + "_count"])
                    self.assertEqual(compact[side]["token_error"], {"type": "ValueError", "message": side})

    def test_successful_empty_lists_match(self):
        record = self.render([], [])
        self.assertEqual(record["status"], "MATCH")
        self.assertTrue(record["token_ids"]["match"])

    def test_differences_remain_distinct_from_token_errors(self):
        self.assertEqual(self.render([1], [2])["status"], "TOKEN_DIFF")
        record = self.render(ValueError("reference"), [1], encoder_text="different")
        self.assertEqual(record["status"], "DIFF")
        self.assertFalse(record["token_ids"]["match"])


class SavedEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads(RESULTS.read_text(encoding="utf-8"))
        cls.raw_rows = [json.loads(line) for line in RUNS.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_schema_and_summary(self):
        self.assertEqual(self.results["schema_version"], 1)
        self.assertEqual(
            self.results["base_commit"],
            "cba3ceef871fff45c754eecf157fbbf11ce24943",
        )
        self.assertEqual(self.results["template"]["revision"], "08c8657f02291e11b6f6b63e0e16014f8e748518")
        self.assertEqual(self.results["template"]["sha256"], probe.TEMPLATE_SHA256)
        self.assertEqual(self.results["summary"], probe.summary(self.results["cases"]))

    def test_observed_summary_is_locked(self):
        self.assertEqual(
            self.results["summary"]["status_counts"],
            {"BOTH_ERROR": 2, "DIFF": 17, "MATCH": 30, "ONE_ERROR_REFERENCE": 8},
        )
        self.assertEqual(
            self.results["summary"]["by_category"],
            {
                "claim_aliases": {"DIFF": 4, "MATCH": 6},
                "claim_none": {"DIFF": 3, "MATCH": 4},
                "claim_tool_arguments": {"BOTH_ERROR": 1, "MATCH": 5, "ONE_ERROR_REFERENCE": 3},
                "claim_tool_result_turn": {"MATCH": 5},
                "control": {"BOTH_ERROR": 1, "MATCH": 6},
                "extension": {"DIFF": 3, "MATCH": 2, "ONE_ERROR_REFERENCE": 3},
                "mode_baseline": {"DIFF": 3, "MATCH": 1, "ONE_ERROR_REFERENCE": 2},
                "other": {"DIFF": 4, "MATCH": 1},
            },
        )

    def test_todo_claim_statuses_are_locked(self):
        statuses = {case["id"]: case["status"] for case in self.results["cases"]}
        expected = {
            "none_alone": "MATCH",
            "none_with_thinking_true": "DIFF",
            "none_with_enable_thinking_true": "DIFF",
            "none_with_thinking_mode_thinking": "DIFF",
            "alias_thinking_false_enable_true": "DIFF",
            "alias_thinking_none": "DIFF",
            "alias_enable_thinking_none": "DIFF",
            "alias_both_none": "DIFF",
            "tool_only_user_turn_drop_default": "MATCH",
            "tool_only_user_turn_drop_disabled": "MATCH",
            "tool_only_user_turn_then_assistant": "MATCH",
            "tool_args_dict": "MATCH",
            "tool_args_string_json_object": "ONE_ERROR_REFERENCE",
            "tool_args_string_empty_object": "ONE_ERROR_REFERENCE",
            "tool_args_string_plain": "ONE_ERROR_REFERENCE",
            "tool_args_missing": "BOTH_ERROR",
            "mode_invalid_auto": "ONE_ERROR_REFERENCE",
            "extension_effort_alias_ultra": "ONE_ERROR_REFERENCE",
            "extension_empty_assistant_reasoning": "DIFF",
        }
        for case_id, status in expected.items():
            with self.subTest(case_id=case_id):
                self.assertEqual(statuses[case_id], status)

    def test_records_are_consistent_with_their_status(self):
        for case in self.results["cases"]:
            with self.subTest(case_id=case["id"]):
                status = case["status"]
                self.assertIn(
                    status,
                    {"MATCH", "DIFF", "BOTH_ERROR", "ONE_ERROR_REFERENCE", "ONE_ERROR_ENCODER"},
                )
                self.assertNotIn("text", case["reference"])
                self.assertNotIn("text", case["encoder"])
                if status == "MATCH":
                    self.assertTrue(case["token_ids"]["match"])
                    self.assertNotIn("first_text_diff", case)
                elif status == "DIFF":
                    self.assertIn("first_text_diff", case)
                elif status == "BOTH_ERROR":
                    self.assertEqual(case["reference"]["status"], "error")
                    self.assertEqual(case["encoder"]["status"], "error")
                    self.assertIsInstance(case["error_type_match"], bool)
                elif status == "ONE_ERROR_REFERENCE":
                    self.assertEqual(case["reference"]["status"], "error")
                    self.assertEqual(case["encoder"]["status"], "ok")
                elif status == "ONE_ERROR_ENCODER":
                    self.assertEqual(case["reference"]["status"], "ok")
                    self.assertEqual(case["encoder"]["status"], "error")

    def test_raw_runs_keep_full_outputs(self):
        cases = probe.build_cases()
        self.assertEqual(len(self.raw_rows), len(cases))
        self.assertEqual([row["case"]["id"] for row in self.raw_rows], [case["id"] for case in cases])
        for row in self.raw_rows:
            result = row["result"]
            for side in ("reference", "encoder"):
                if result[side]["status"] == "ok":
                    self.assertIn("text", result[side])
                else:
                    self.assertIn("error", result[side])


if __name__ == "__main__":
    unittest.main()

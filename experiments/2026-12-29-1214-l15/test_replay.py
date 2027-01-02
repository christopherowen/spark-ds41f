"""Offline regression tests for the single-order probe."""

import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import replay


def lookup(arguments='{"order": "A731"}', name="lookup"):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


class ToolScore(unittest.TestCase):
    def evaluate(self, message, finish="tool_calls"):
        choice = {"message": message, "finish_reason": finish}
        response = {"model": "base", "choices": [choice]}
        with patch.object(
            replay.urllib.request,
            "urlopen",
            return_value=io.BytesIO(json.dumps(response).encode()),
        ):
            row = replay.run(
                ("https://example.invalid/v1", "base", "base", "tool", False)
            )
        self.assertNotIn("error", row)
        return row["ok"]

    def test_one_call(self):
        self.assertTrue(
            self.evaluate({"tool_calls": [lookup(' { "order" : "A731" } ')]})
        )

    def test_extra_calls(self):
        wrong = lookup('{"order":"B999"}')
        for calls in ([lookup(), wrong], [wrong, lookup()], [lookup(), lookup()]):
            with self.subTest(calls=calls):
                self.assertFalse(self.evaluate({"tool_calls": calls}))

    def test_missing_or_malformed(self):
        for message in (
            None,
            {},
            *(
                {"tool_calls": v}
                for v in (
                    None,
                    [],
                    {},
                    [None],
                    [{}],
                    [{"type": "function"}],
                    [dict(lookup(), type="custom")],
                    [lookup(name="other")],
                )
            ),
        ):
            with self.subTest(message=message):
                self.assertFalse(self.evaluate(message))

    def test_arguments(self):
        for args in (
            None,
            {},
            "",
            "{",
            "null",
            '["A731"]',
            '{"order":"B999"}',
            '{"order":"A731","extra":1}',
            '{"order":"B999","order":"A731"}',
        ):
            with self.subTest(args=args):
                self.assertFalse(self.evaluate({"tool_calls": [lookup(args)]}))

    def test_finish_reason(self):
        for reason in (None, "stop", "length"):
            with self.subTest(reason=reason):
                self.assertFalse(self.evaluate({"tool_calls": [lookup()]}, reason))


class ReceiptTests(unittest.TestCase):
    def test_saved_runs(self):
        from summarize import results

        summary = results()
        self.assertEqual(
            summary, json.loads(Path(__file__).with_name("results.json").read_text())
        )
        for boot in ("first", "reboot"):
            for route in ("base", "weightless"):
                arm = summary[boot][route]
                self.assertEqual((arm["requests"], arm["passed"]), (27, 27))
                self.assertEqual(
                    arm["tool_calls_by_path"],
                    {
                        path: {"requests": 1, "passed": 1}
                        for path in ("direct", "gateway")
                    },
                )

"""Offline checks for the saved crossover and its failure modes."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import probe_prefix_replay_logprobs as probe


ROOT = Path(__file__).resolve().parent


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

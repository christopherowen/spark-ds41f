"""The host sizes a shape's graphs and step budget by the engine's own rule."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import recipe  # noqa: E402
from spark_ds41f.config import read_cluster  # noqa: E402

PROFILE = "experiments/2026-12-25-draft-depth/tp4-switched-dev.json"
BASE = "experiments/2026-12-24-candidate-90/tp4-switched-dev.json"


def _engine_rule():
    path = ROOT / "packages/spark_ds41/spark_ds41/scheduler/draft_depth.py"
    spec = importlib.util.spec_from_file_location("draft_depth", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _arg(cluster: dict, flag: str) -> str:
    args = cluster["serve_args"]
    return args[args.index(flag) + 1]


class DraftDepthSizingTest(unittest.TestCase):
    def test_host_and_engine_count_the_same_rows(self):
        engine = _engine_rule()
        self.assertEqual(recipe.LONG_DRAFT_STREAMS, engine.MAX_LONG_REQUESTS)
        for streams in range(1, 129):
            for drafts in range(1, 9):
                with self.subTest(streams=streams, drafts=drafts):
                    self.assertEqual(
                        recipe.decode_rows(streams, drafts, engine.TRAINED_BLOCK),
                        engine.decode_rows(streams, drafts))

    def test_an_image_with_one_depth_keeps_its_rows(self):
        for streams in (4, 8, 32):
            self.assertEqual(recipe.decode_rows(streams, 7), streams * 8)

    def test_a_usual_depth_is_a_positive_integer(self):
        for bad in (0, -1, "5", True):
            with self.subTest(usual=bad), self.assertRaises(SystemExit):
                recipe.decode_rows(8, 7, bad)

    def test_the_profile_keeps_the_seats_graphs_and_budget_of_five_drafts(self):
        profile, base = read_cluster(PROFILE), read_cluster(BASE)
        self.assertEqual(profile["usual_drafts"], _engine_rule().TRAINED_BLOCK)
        for flag in ("--max-num-seqs", "--max-num-batched-tokens", "--max-cudagraph-capture-size",
                     "--long-prefill-token-threshold", "--compilation-config"):
            with self.subTest(flag=flag):
                self.assertEqual(_arg(profile, flag), _arg(base, flag))
        drafts = [json.loads(_arg(c, "--speculative-config"))["num_speculative_tokens"] for c in (profile, base)]
        self.assertEqual(drafts, [7, 5])
        self.assertEqual(recipe.capture_problems(profile), ([], []))


if __name__ == "__main__":
    unittest.main()

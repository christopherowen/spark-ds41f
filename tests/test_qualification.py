"""Regression coverage for release evidence and the pinned Sonar output."""
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import sonar_table
from spark_ds41f import qualification


class QualificationTest(unittest.TestCase):
    def test_published_1221_tables_retain_all_thirteen_regressions(self):
        suites = Path(__file__).resolve().parents[1] / "manifests/suites"
        errors = []
        for source in suites.glob("2026-12-21-spark-ds41f-1221-tp4*/release-table.txt"):
            rows = source.read_text().split("\n\n", 1)[0].splitlines()
            index = json.loads(source.with_name("suite.json").read_text())
            floors, _ = sonar_table.floors_for(index)
            errors.extend(qualification.verdict_problems(rows, index["suite"]["steps"], floors))
        self.assertEqual(len(errors), 13, errors)
        self.assertTrue(all("worse" in row for row in errors), errors)

    def test_three_same_basenames_keep_separate_accounting(self):
        labels = ["first/tp4-ring-b1", "release/tp4-ring-b1", "repeat/tp4-ring-b1"]
        names = sonar_table.display_names(labels, "other/tp4-ring-b1")
        self.assertEqual(len(set(names.values())), 4)

    def test_incomplete_or_unrecognized_verdict_fails(self):
        good = "c8: output tok/s   -0.02%  1.00%  +0.30%  -  1.30%  same"
        self.assertEqual(qualification.verdict_problems([good]), [])
        self.assertTrue(qualification.verdict_problems([]))
        self.assertTrue(qualification.verdict_problems([good, "grid: truncated"]))
        self.assertTrue(qualification.verdict_problems([good], [{"id": "c16", "command": "run"}]))
        self.assertTrue(qualification.verdict_problems([good], [{"id": "c8", "command": "run"}], {"c8": 1}))

    def test_table_requires_one_build_two_boots_and_every_receipt(self):
        def render(*args, emit, **kwargs):
            emit("verdicts: ref -> first\nc32: output tok/s  +0.40%  0.97%  +0.64%  -  1.62%  same")
            emit("\n######## ref -> first", flush=True)

        client = SimpleNamespace(table=render, compare_results=None, read_json=None,
                                 main=None, digest=lambda _: "digest")
        with tempfile.TemporaryDirectory() as tmp, patch.object(sonar_table.sonar, "module", return_value=client):
            root = Path(tmp)
            labels = ["first", "ref", "repeat"]
            definition = {"name": "c32", "steps": [{"id": "c32", "command": "run"}]}
            node = {"image_id": "sha", "image_content_sha256": "content",
                    "image_labels": {"vllm.tree": "tree"}, "checkout": "commit"}
            for label in labels:
                path = root / "run" / label
                path.mkdir(parents=True)
                identity = {"image": "image", "cluster_config_sha256": "profile",
                            "nodes": {"rank0": dict(node, container_started_at=label)}}
                receipt = {"suite": definition, "suite_sha256": "digest", "finished_utc": "end",
                           "metadata": {"identity": identity},
                           "steps": [dict(definition["steps"][0], exit=0, output="c32.json")]}
                (path / "suite.json").write_text(json.dumps(receipt))
                (path / "c32.json").write_text("{}")

            def errors():
                with redirect_stdout(io.StringIO()):
                    return sonar_table.table("run", labels, root)

            self.assertEqual(errors(), [])
            for k, changed in [("image_id", "other"), ("image_content_sha256", "other"),
                               ("image_labels", {"vllm.tree": "other"}), ("checkout", "other"),
                               ("container_started_at", "first")]:
                altered = copy.deepcopy(receipt)
                altered["metadata"]["identity"]["nodes"]["rank0"][k] = changed
                (path / "suite.json").write_text(json.dumps(altered))
                self.assertTrue(errors(), k)
            (path / "suite.json").write_text(json.dumps(receipt))
            (path / "c32.json").unlink()
            self.assertTrue(errors())
            receipt["steps"][0]["exit"] = 1
            (path / "suite.json").write_text(json.dumps(receipt))
            self.assertTrue(any("failed or skipped" in problem for problem in errors()))


if __name__ == "__main__":
    unittest.main()

"""The joint arithmetic arms are pinned to r20, test-only and complete."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXP = Path("experiments/2026-12-12-c82-fidelity")
BASE = Path("experiments/2026-10-26-spark-ds41f-candidate/candidate-82")
sys.path[:0] = [str(ROOT), str(ROOT / EXP)]
from spark_ds41f.config import read_cluster
import spark_five as five
import ripal_five as replay


class JointRounding(unittest.TestCase):
    def test_exact_sources(self):
        source = ROOT / "packages/spark_ds41/spark_ds41"
        for arm in five.ARMS:
            files = dict(five.render(source, arm))
            self.assertIn("FullPlan as IndexerV41Plan", files["tilelang/indexer.py"])
            self.assertIn("score_width=score_width", files["tilelang/attention.py"])
            self.assertEqual("tilelang/router.py" in files, arm == "before")
            if arm == "after":
                self.assertIn("keep_sum(result)", files["spark_tp4_sums.py"])
                self.assertIn("keep_sum(parts)", files["spark_tp4_sums.py"])
                self.assertNotIn("all_reduce(out).bfloat16()", files["spark_projection_check.py"])
                self.assertNotIn("T.Cast(T.bfloat16, pooled)", files["tilelang/compress.py"])
                self.assertIn("self.weights_proj.out_dtype = torch.float32", files["model/attention.py"])
                self.assertIn("parts.dtype != torch.float32", files["model/glp.py"])
                steer = files["tilelang/glp.py"]
                self.assertEqual(steer.count("parts: T.Tensor((world, tokens, hidden), T.float32)"), 2)
                self.assertIn("residual: T.Tensor((tokens, hc_mult, hidden), T.bfloat16)", steer)
                self.assertEqual(steer.count("if rows[t] == 0:"), 2)
                mhc = files["tilelang/mhc.py"]
                self.assertIn("av[v] = T.Cast(T.float32, xv[v])", mhc)
                self.assertIn("red[0] += col[v] * col[v]", mhc)
                self.assertEqual(mhc.count("cv[v] = C[pid,"), 3)
                self.assertNotIn("xv[v] = T.Cast(T.bfloat16, av[v])", mhc)

    def test_external_source_changes_invalidate_the_warm_index(self):
        source = ROOT / "packages/spark_ds41/spark_ds41"
        sources = dict(five.render(source, "after"))
        key = five.source_key(sources)
        self.assertEqual(key, five.source_key(dict(reversed(list(sources.items())))))
        for name in sources:
            self.assertNotEqual(key, five.source_key({**sources, name: sources[name] + "# changed"}))
        self.assertEqual(3, len({five.source_key(dict(five.render(source, a))) for a in five.ARMS}))
        self.assertIn('"SPARK_DS41F_"', (source / "tilelang/prepare.py").read_text())

    def test_require_the_actual_output_not_just_the_grade(self):
        item = dict(correct=False, edits=2)
        tasks = {"ced-8": dict(after=item, output_sha256="one")}
        rows = {"c1-l1-t8": dict(**item, output="one")}
        replay.match_screen(rows, tasks)
        rows["c1-l1-t8"]["output"] = "two"
        with self.assertRaisesRegex(replay.fidelity.InvalidProbe, "c1-l1-t8"):
            replay.match_screen(rows, tasks)

    def test_reject_duplicate_and_unpaired_panels(self):
        with self.assertRaisesRegex(replay.fidelity.InvalidProbe, "control, before and after"):
            replay.report(None, None, None, dict(control="x", before="x", after="z"))
        with self.assertRaisesRegex(replay.fidelity.InvalidProbe, "baseline"):
            replay.matched_panels(ROOT, dict(after="z", control="x"), "control")

    def test_only_diagnostics(self):
        normal = read_cluster(str(BASE / "tp4.json"))
        for arm in five.ARMS:
            cfg = read_cluster(str(EXP / f"tp4-five-{arm}.json"))
            self.assertEqual(cfg["environment"].pop("SPARK_DS41F_RIPAL_ROUND"), arm)
            mounts = cfg["container"]["mounts"]
            extra = [v for v in mounts if v[1].endswith((".pth", ".py"))]
            self.assertEqual(len(extra), 5)
            for item in extra:
                src, dst, mode = item
                self.assertEqual(mode, "ro")
                self.assertEqual(src, "{checkout}/" + str(EXP / Path(dst).name))
                self.assertTrue((ROOT / EXP / Path(dst).name).is_file())
                mounts.remove(item)
            for field in ("environment", "container", "model", "serve_args"):
                self.assertEqual(normal[field], cfg[field])


if __name__ == "__main__":
    unittest.main()

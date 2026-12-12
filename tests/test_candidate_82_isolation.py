"""Run release diagnostics only from their dedicated candidate overlays."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spark_ds41f.config import read_cluster

CANDIDATE = ROOT / "experiments/2026-10-26-spark-ds41f-candidate/candidate-82"
PROBES = ROOT / "experiments/2026-12-12-c82-r14"
CONTROLS = {
    "SPARK_DS41F_R14_CONTROL", "SPARK_DEAD_ARM", "VLLM_SERVER_DEV_MODE",
    "VLLM_DS41_LOOP_CED_REPLAY_WINDOW", "VLLM_DS41_CED_REPLAY_WINDOW",
}
MODULES = ("spark_arithmetic_probe", "spark_dead_probe", "model_watch", "sitecustomize")


class ReleaseIsolation(unittest.TestCase):
    def test_normal_profiles_have_no_release_hooks(self):
        profiles = [path for path in CANDIDATE.glob("*.json")
                    if path.stem.startswith(("tp", "pp")) and not path.stem.endswith("-dev")]
        self.assertGreaterEqual(len(profiles), 16)
        images = set()
        for path in profiles:
            with self.subTest(profile=path.name):
                cluster = read_cluster(str(path.relative_to(ROOT)))
                images.add(cluster["container"]["image"])
                self.assertFalse(CONTROLS.intersection(cluster["environment"]))
                for src, dst, *_ in cluster["container"]["mounts"]:
                    self.assertFalse(dst.endswith((".pth", ".py")), (src, dst))
                    self.assertNotIn("/experiments/", src)
                launch = json.dumps([cluster["environment"], cluster["container"], cluster["serve_args"]])
                for name in MODULES:
                    self.assertNotIn(name, launch)
        self.assertEqual(len(images), 1)

    def test_diagnostic_entry_points_stay_external(self):
        for arm in ("activation", "router"):
            cluster = read_cluster(str((PROBES / f"tp4-{arm}.json").relative_to(ROOT)))
            self.assertEqual(cluster["environment"]["SPARK_DS41F_R14_CONTROL"], arm)
            mounts = {Path(dst).name: mode for _, dst, mode in cluster["container"]["mounts"]}
            self.assertEqual(mounts["spark_arithmetic_probe.py"], "ro")
            self.assertEqual(mounts["zz_spark_arithmetic_probe.pth"], "ro")
        package = ROOT / "packages/spark_ds41/spark_ds41"
        for path in package.rglob("*.py"):
            source = path.read_text()
            for symbol in ("SPARK_DS41F_R14_CONTROL", "SPARK_DEAD_ARM",
                           "spark_arithmetic_probe", "spark_dead_probe"):
                self.assertNotIn(symbol, source, str(path))


if __name__ == "__main__":
    unittest.main()

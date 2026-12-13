"""Keep the ordinary release profiles free of diagnostic code and overrides."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spark_ds41f.config import cluster_recipe, read_cluster

CANDIDATE = ROOT / "experiments/2026-10-26-spark-ds41f-candidate/candidate-82"


class ReleaseIsolation(unittest.TestCase):
    def test_normal_profiles_share_the_runtime_and_prompt_replay_policy(self):
        profiles = [path for path in CANDIDATE.glob("*.json")
                    if path.stem.startswith(("tp", "pp")) and not path.stem.endswith("-dev")]
        self.assertGreaterEqual(len(profiles), 16)
        images = set()
        key = cluster_recipe.PROMPT_REPLAY_ENV
        window = json.loads((ROOT / "state/config.json").read_text())["text_config"]["sliding_window"]
        self.assertEqual(window, 128)
        self.assertEqual(cluster_recipe.CED_REPLAY_WINDOW_MIN, window)
        for path in profiles:
            with self.subTest(profile=path.name):
                profile = json.loads(path.read_text())
                base = profile["extends"]
                inherited = read_cluster(base["config"], base["shape"])
                self.assertFalse(profile["set"].get("environment"))
                cluster = read_cluster(str(path.relative_to(ROOT)))
                images.add(cluster["container"]["image"])
                # No per-shape copy of the value. Keep loop replay inherited too.
                self.assertNotIn(key, cluster["environment"])
                self.assertNotIn(cluster_recipe.LOOP_CED_WINDOW, cluster["environment"])
                self.assertNotIn("ced_replay_window", cluster["loop"])
                override = {"environment": {key: str(2 * window)}}
                sited = cluster_recipe.with_site_settings(cluster, override)
                self.assertEqual(sited["environment"][key], str(2 * window))
                dev = read_cluster(str(path.with_stem(path.stem + "-dev").relative_to(ROOT)))
                self.assertNotIn(key, dev["environment"])
                # Concurrent arrivals should inherit the release's idle admission policy.
                for name in ("VLLM_IDLE_BURST_COALESCE_MS", "VLLM_IDLE_BURST_QUIET_MS"):
                    for resolved in (cluster, dev):
                        self.assertEqual(resolved["environment"][name], inherited["environment"][name])
                self.assertNotIn("VLLM_SERVER_DEV_MODE", cluster["environment"])
                self.assertEqual(cluster["container"]["mounts"], inherited["container"]["mounts"])
        self.assertEqual(len(images), 1)


if __name__ == "__main__":
    unittest.main()

"""Keep the ordinary release profiles free of diagnostic code and overrides."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spark_ds41f.config import read_cluster

CANDIDATE = ROOT / "experiments/2026-10-26-spark-ds41f-candidate/candidate-82"


class ReleaseIsolation(unittest.TestCase):
    def test_normal_profiles_share_the_runtime_and_prompt_replay_policy(self):
        profiles = [path for path in CANDIDATE.glob("*.json")
                    if path.stem.startswith(("tp", "pp")) and not path.stem.endswith("-dev")]
        self.assertGreaterEqual(len(profiles), 16)
        images = set()
        # Twenty decoder layers, each reaching back 127 positions.
        replay = str(((1 + 20 * (128 - 1) + 127) // 128) * 128)
        for path in profiles:
            with self.subTest(profile=path.name):
                profile = json.loads(path.read_text())
                base = profile["extends"]
                inherited = read_cluster(base["config"], base["shape"])
                self.assertEqual(profile["set"]["environment"], {"VLLM_DS41_CED_REPLAY_WINDOW": replay})
                cluster = read_cluster(str(path.relative_to(ROOT)))
                images.add(cluster["container"]["image"])
                self.assertEqual(cluster["environment"]["VLLM_DS41_CED_REPLAY_WINDOW"], replay)
                self.assertNotIn("VLLM_SERVER_DEV_MODE", cluster["environment"])
                self.assertEqual(cluster["container"]["mounts"], inherited["container"]["mounts"])
        self.assertEqual(len(images), 1)


if __name__ == "__main__":
    unittest.main()

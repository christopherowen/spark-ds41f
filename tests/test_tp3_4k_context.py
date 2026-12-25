"""tp3-triangle-4k at a 1M context limit: what changes, what the pool holds, and that the
doctor still knows the shape."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import kv_capacity  # noqa: E402
from spark_ds41f import doctor  # noqa: E402
from spark_ds41f.config import read_cluster  # noqa: E402

BASE = "experiments/2026-12-24-candidate-90/tp3-triangle-4k.json"
FOLDER = "experiments/2026-12-25-tp3-triangle-4k-1m"
PROFILES = (f"{FOLDER}/tp3-triangle-4k.json", f"{FOLDER}/tp3-triangle-4k-dev.json")


def arg(cluster: dict, flag: str) -> int:
    args = cluster["serve_args"]
    return int(args[args.index(flag) + 1])


class ContextTest(unittest.TestCase):
    def test_only_the_context_limit_changes(self):
        base = read_cluster(BASE)
        for path in PROFILES:
            with self.subTest(profile=path):
                profile = read_cluster(path)
                changed = [(a, b) for a, b in zip(base["serve_args"], profile["serve_args"], strict=True) if a != b]
                self.assertEqual(changed, [("262144", "1048576")])
                environment = dict(profile["environment"])
                environment.pop("VLLM_SERVER_DEV_MODE", None)
                self.assertEqual(environment, base["environment"])
                for key in ("container", "host", "fabric", "nodes_config", "l2_prefetch", "drafts"):
                    self.assertEqual(profile.get(key), base.get(key), key)

    def test_the_pool_holds_two_full_prompts(self):
        profile = read_cluster(PROFILES[0])
        text = json.loads((ROOT / "state/config.json").read_text())["text_config"]
        args = profile["serve_args"]
        spec = json.loads(args[args.index("--speculative-config") + 1])
        drafts = spec["num_speculative_tokens"]
        geometry = kv_capacity.geometry(text, arg(profile, "--block-size"), drafts)
        held = kv_capacity.capacity(geometry, {
            "max_model_len": arg(profile, "--max-model-len"),
            "max_num_seqs": arg(profile, "--max-num-seqs"),
            "max_num_batched_tokens": arg(profile, "--max-num-batched-tokens"),
            "kv_cache_memory_bytes": arg(profile, "--kv-cache-memory-bytes"),
        }, drafts)
        self.assertEqual(held["full_contexts"], 2)
        self.assertEqual(held["every_sequence_tokens"], 289_024)


class ShapeTest(unittest.TestCase):
    """The page size tells the two triangle shapes apart: both may serve 1M tokens."""

    def test_the_doctor_knows_the_shape_at_either_limit(self):
        for path in (BASE, *PROFILES):
            with self.subTest(profile=path):
                self.assertEqual(doctor._cluster_shape(read_cluster(path)), "tp3-triangle-4k")

    def test_the_64k_triangle_stays_itself(self):
        path = "experiments/2026-12-24-candidate-90/tp3-triangle.json"
        self.assertEqual(doctor._cluster_shape(read_cluster(path)), "tp3-triangle")
        smaller = read_cluster(path)
        args = smaller["serve_args"]
        args[args.index("--max-model-len") + 1] = "262144"
        self.assertEqual(doctor._cluster_shape(smaller), "tp3-triangle")

    def test_no_drift_is_reported_against_its_own_profile(self):
        nodes = {"nodes": [{}, {}, {}]}
        for path in PROFILES:
            with self.subTest(profile=path):
                cluster = read_cluster(path)
                upstreams = json.loads((ROOT / cluster["upstreams_config"]).read_text())
                self.assertEqual(doctor.qualified_recipe_problems(cluster, nodes, upstreams), [])


if __name__ == "__main__":
    unittest.main()

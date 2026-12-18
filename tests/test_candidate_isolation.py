"""Keep the ordinary release profiles free of diagnostic code and raw feature env vars."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spark_ds41f.config import cluster_recipe, read_cluster

import re

CANDIDATE_ROOT = ROOT / "experiments/2026-10-26-spark-ds41f-candidate"
CANDIDATE = max(
    (
        path
        for path in CANDIDATE_ROOT.glob("candidate-*")
        if path.is_dir() and re.fullmatch(r"candidate-\d+", path.name) and (path / "cluster.json").is_file()
    ),
    key=lambda path: int(path.name.split("-")[1]),
)
CANDIDATE_RECIPE = str((CANDIDATE / "cluster.json").relative_to(ROOT))
FORBIDDEN_ENV_PREFIXES = (
    "SPARK_DS41F_",
    "VLLM_IDLE_BURST_",
    "VLLM_LATE_ADMISSION_",
    "VLLM_L2_PREFETCH_",
    "VLLM_ROCE_AUX_",
    "VLLM_SINK_",
    "VLLM_PP_SPARKNET_",
)


def _additional_config(cluster: dict) -> dict:
    args = cluster["serve_args"]
    return json.loads(args[args.index("--additional-config") + 1])


class ReleaseIsolation(unittest.TestCase):
    def test_normal_profiles_share_the_runtime_and_typed_feature_policy(self):
        profiles = sorted(
            path for path in CANDIDATE.glob("*.json")
            if path.stem.startswith(("tp", "pp")) and not path.stem.endswith("-dev")
        )
        self.assertEqual(len(profiles), 16)
        images = set()
        window = json.loads((ROOT / "state/config.json").read_text())["text_config"]["sliding_window"]
        self.assertEqual(window, 128)
        self.assertEqual(cluster_recipe.CED_REPLAY_WINDOW_MIN, window)

        for path in profiles:
            with self.subTest(profile=path.name):
                profile = json.loads(path.read_text())
                base = profile["extends"]
                self.assertEqual(base["config"], CANDIDATE_RECIPE)
                inherited = read_cluster(base["config"], base["shape"])
                self.assertFalse(profile.get("set", {}).get("environment"))

                cluster = read_cluster(str(path.relative_to(ROOT)))
                images.add(cluster["container"]["image"])
                dev = read_cluster(str(path.with_stem(path.stem + "-dev").relative_to(ROOT)))

                for resolved in (cluster, dev):
                    env = resolved["environment"]
                    allowed_lora_env = (
                        {cluster_recipe.LORA_DIR, cluster_recipe.LORA_MODEL}
                        if resolved.get("lora")
                        else set()
                    )
                    leaked = sorted(
                        key for key in env
                        if (key.startswith("VLLM_DS41_") and key not in allowed_lora_env)
                        or key.startswith(FORBIDDEN_ENV_PREFIXES)
                    )
                    self.assertEqual(leaked, [])
                    self.assertNotIn(cluster_recipe.PROMPT_REPLAY_ENV, env)

                    spec_cfg = json.loads(
                        resolved["serve_args"][resolved["serve_args"].index("--speculative-config") + 1]
                    )
                    self.assertNotIn("dead_rows_tau", spec_cfg)

                    add_cfg = _additional_config(resolved)
                    self.assertEqual(add_cfg, _additional_config(inherited))
                    self.assertEqual(add_cfg["ced"], {"replay_window": window, "prefix_extend": False})
                    self.assertEqual(add_cfg["scheduler"]["idle_burst_coalesce_ms"], 20)
                    self.assertEqual(add_cfg["scheduler"]["idle_burst_quiet_ms"], 0.4)
                    if base["shape"].startswith("pp2-"):
                        self.assertNotIn("late_admission_layer", add_cfg["scheduler"])
                        self.assertEqual(add_cfg["pipeline_parallel"], {"sparknet_p2p": True})
                        self.assertNotIn("dead_rows_tau", add_cfg)
                    else:
                        self.assertEqual(add_cfg["scheduler"]["late_admission_layer"], 30)
                        self.assertGreater(add_cfg["dead_rows_tau"], 0.0)
                    self.assertIs(add_cfg["l2_prefetch"]["enabled"], True)
                    self.assertEqual(add_cfg["l2_prefetch"]["wo_mb"], 15)
                    self.assertEqual(add_cfg["l2_prefetch"]["ffn_mb"], 12)
                    self.assertEqual(add_cfg["l2_prefetch"]["next_mb"], 12)
                    self.assertIsInstance(add_cfg["display_carveout_weights"], bool)
                    self.assertEqual(
                        add_cfg["sink"],
                        {
                            "enabled": True,
                            "threshold": 70000.0,
                            "low_threshold": 40000.0,
                            "bos_cos_threshold": 0.7,
                        },
                    )
                    self.assertNotIn("loop", resolved)
                    self.assertEqual(resolved.get("lora"), inherited.get("lora"))
                    self.assertEqual(
                        resolved["lora"]["served_model_name"],
                        "deepseek-v4.1-flash-ultra",
                    )
                    self.assertEqual(env.get(cluster_recipe.LORA_DIR), cluster_recipe.LORA_TARGET)
                    self.assertEqual(env.get(cluster_recipe.LORA_MODEL), "deepseek-v4.1-flash-ultra")
                    self.assertEqual(resolved.get("glp"), inherited.get("glp"))
                    self.assertEqual(
                        resolved["glp"]["served_model_name"],
                        "deepseek-v4.1-flash-weightless",
                    )

                override = {"ced": {"replay_window": 2 * window, "prefix_extend": True}}
                sited = cluster_recipe.with_site_settings(cluster, override)
                self.assertEqual(sited["ced"], {"replay_window": 2 * window, "prefix_extend": True})
                self.assertEqual(
                    _additional_config(sited)["ced"],
                    {"replay_window": 2 * window, "prefix_extend": True},
                )

                self.assertNotIn("VLLM_SERVER_DEV_MODE", cluster["environment"])
                self.assertEqual(dev["environment"].get("VLLM_SERVER_DEV_MODE"), "1")
                self.assertEqual(cluster["container"]["mounts"], inherited["container"]["mounts"])
        self.assertEqual(len(images), 1)


if __name__ == "__main__":
    unittest.main()

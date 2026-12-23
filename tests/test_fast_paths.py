"""Every shape runs every fast path, or this file says why not.

A path limited to the shape it was measured on otherwise looks like a decision. Add a
path here when it lands. When a shape gains one, delete its entry: a stale entry fails too.
"""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spark_ds41f.config import read_cluster

RECIPE = "config/cluster.json"
OUTPUT_GROUPS = 8  # o_groups of the checkpoint

UNEVEN = "the last node holds fewer heads: needs sp_prefill.uneven_full_heads and about 2 GiB more per node, not measured"
EMPTY = "a node holds no heads: not written, and no site with more than four nodes to run it on"
OFFLOAD = "expert offload needs the memory"
STAGES = "switched off by experiments/2026-12-18-tilelang-prefill, which records no measurement for it"
PP_NCCL = "experiments/2026-12-23-bypassed-fast-paths section 5 replaces PyNCCL, not measured"

# path -> shape -> why the shape does without it
EXCEPTIONS = {
    "full-head prefill": {
        "tp2-direct": OFFLOAD, "tp2-switched": OFFLOAD,
        "tp3-triangle": UNEVEN, "tp3-switched": UNEVEN, "tp3-triangle-4k": UNEVEN,
        "pp2-tp3-switched": UNEVEN,
        "tp5-switched": EMPTY, "tp6-switched": EMPTY, "tp7-switched": EMPTY,
    },
    "layer-segmented prefill": dict.fromkeys(
        ("pp2-tp2-ring", "pp2-tp2-switched", "pp2-tp3-switched", "pp2-tp4-switched"), STAGES),
    "DirectMesh without PyNCCL": dict.fromkeys(
        ("pp2-tp2-ring", "pp2-tp2-switched", "pp2-tp3-switched", "pp2-tp4-switched"), PP_NCCL),
}


def _placement():
    path = ROOT / "packages/spark_ds41/spark_ds41/model/placement.py"
    spec = importlib.util.spec_from_file_location("ds41_placement", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rank_groups(tp: int) -> tuple[int, ...]:
    """Output groups per node, padded to the node count (``_sp_wo_rank_groups``)."""
    each = -(-OUTPUT_GROUPS // tp)
    return tuple(max(0, min(OUTPUT_GROUPS - rank * each, each)) for rank in range(tp))


def fast_paths(cluster: dict, placement) -> dict[str, bool]:
    args, env = cluster["serve_args"], cluster["environment"]
    extra = json.loads(args[args.index("--additional-config") + 1])
    tp = int(args[args.index("--tensor-parallel-size") + 1])
    segments = extra.get("scheduler", {}).get("prefill_layer_segments", {})
    return {
        "full-head prefill": not (tp == 2 and extra.get("expert_offload"))
        and placement.full_head_groups_supported(
            rank_groups(tp), uneven=extra.get("sp_prefill", {}).get("uneven_full_heads", False)
        ),
        "layer-segmented prefill": segments.get("enabled") is True,
        "DirectMesh without PyNCCL": env.get("VLLM_DISABLE_PYNCCL") == "1"
        and int(env.get("SPARKNET_ROCE_DIRECT_MESH_MB") or 0) > 0,
    }


class FastPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.placement = _placement()
        cls.shapes = [s for s in json.loads((ROOT / RECIPE).read_text())["shapes"] if s != "tp1"]

    def test_every_shape_runs_every_fast_path_or_records_why_not(self):
        for shape in self.shapes:
            for path, runs in fast_paths(read_cluster(RECIPE, shape), self.placement).items():
                with self.subTest(shape=shape, path=path):
                    reason = EXCEPTIONS[path].get(shape)
                    if runs:
                        self.assertIsNone(reason, "runs the path now: delete its entry")
                    else:
                        self.assertTrue(reason, "misses the path with no recorded reason")

    def test_exceptions_name_real_shapes(self):
        for path, shapes in EXCEPTIONS.items():
            self.assertLessEqual(set(shapes), set(self.shapes), path)

    def test_full_head_rule_by_node_count(self):
        expected = {1: (False, False), 2: (True, True), 3: (False, True), 4: (True, True),
                    5: (False, False), 6: (False, False), 7: (False, False), 8: (True, True)}
        for tp, (even_only, with_uneven) in expected.items():
            groups = rank_groups(tp)
            self.assertEqual(sum(groups), OUTPUT_GROUPS)
            self.assertIs(self.placement.full_head_groups_supported(groups, uneven=False), even_only, tp)
            self.assertIs(self.placement.full_head_groups_supported(groups, uneven=True), with_uneven, tp)


if __name__ == "__main__":
    unittest.main()

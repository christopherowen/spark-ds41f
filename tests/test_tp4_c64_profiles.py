"""Verify 64-concurrency support across TP4 and larger candidate-90 profiles and runtime seams."""

import ast
import json
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spark_ds41f.config import cluster_recipe, read_cluster

CANDIDATE_90 = ROOT / "experiments/2026-12-24-candidate-90"
RELEASE_1221 = "releases/spark-ds41f-1221/cluster.json"


def _arg(cluster: dict, flag: str) -> str:
    args = cluster["serve_args"]
    return args[args.index(flag) + 1]


class Tp4AndLargerConcurrency64Test(unittest.TestCase):
    def test_tp4_and_larger_profiles_serve_64_sequences_with_preserved_prefill_thresholds(self):
        expected_tp4_plus = {
            "tp4": ("tp4-ring", 4, 18816, 18432, "4194304"),
            "tp4-switched": ("tp4-switched", 4, 16768, 16384, "4194304"),
            "tp5-switched": ("tp5-switched", 5, 33152, 32768, "4194304"),
            "tp6-switched": ("tp6-switched", 6, 24960, 24576, "4194304"),
            "tp7-switched": ("tp7-switched", 7, 33152, 32768, "4194304"),
            "tp8-switched": ("tp8-switched", 8, 33152, 32768, "1048576"),
        }
        for stem, (base_shape, tp, mnbt, threshold, dispatch_max) in expected_tp4_plus.items():
            for suffix in ("", "-dev"):
                profile_rel = f"experiments/2026-12-24-candidate-90/{stem}{suffix}.json"
                with self.subTest(profile=profile_rel):
                    resolved = read_cluster(profile_rel)
                    base = read_cluster(RELEASE_1221, base_shape)
                    self.assertEqual(int(_arg(resolved, "--tensor-parallel-size")), tp)
                    self.assertEqual(int(_arg(resolved, "--max-num-seqs")), 64)
                    self.assertEqual(int(_arg(resolved, "--max-num-batched-tokens")), mnbt)
                    self.assertEqual(int(_arg(resolved, "--long-prefill-token-threshold")), threshold)
                    self.assertEqual(_arg(resolved, "--long-prefill-token-threshold"), _arg(base, "--long-prefill-token-threshold"))
                    self.assertEqual(int(_arg(resolved, "--max-cudagraph-capture-size")), 384)
                    comp = json.loads(_arg(resolved, "--compilation-config"))
                    self.assertEqual(comp["cudagraph_capture_sizes"], cluster_recipe.capture_sizes(384))
                    self.assertEqual(len(comp["cudagraph_capture_sizes"]), 44)
                    self.assertEqual(comp["cudagraph_capture_sizes"][:32], cluster_recipe.capture_sizes(192))
                    self.assertEqual(comp["cudagraph_capture_sizes"][31:], list(range(192, 385, 16)))
                    self.assertEqual(cluster_recipe.capture_problems(resolved), ([], []))
                    env = resolved["environment"]
                    self.assertEqual(env["SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES"], "4194304")
                    self.assertEqual(env["SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES"], dispatch_max)

    def test_smaller_shapes_keep_their_existing_concurrency_and_buffers(self):
        smaller = {
            "tp1": 4,
            "tp2-direct": 8,
            "tp2-switched": 8,
            "tp3-triangle": 16,
            "tp3-switched": 16,
            "tp3-triangle-4k": 8,
        }
        for stem, seqs in smaller.items():
            resolved = read_cluster(f"experiments/2026-12-24-candidate-90/{stem}.json")
            self.assertEqual(int(_arg(resolved, "--max-num-seqs")), seqs, stem)
            if stem != "tp1":
                self.assertEqual(resolved["environment"]["SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES"], "2097152", stem)

    def test_two_step_tile_rows_and_secondary_graphs_and_waiting_scan_cover_c64(self):
        gemm_src = (ROOT / "packages/spark_ds41/spark_ds41/tilelang/gemm.py").read_text()
        gemm_tree = ast.parse(gemm_src)
        keep = {"DECODE_ROWS", "DECODE_TILE_ROWS", "WIDE_DECODE", "decode_tile_rows", "two_step_tile_rows"}
        body = []
        for node in gemm_tree.body:
            names = (
                [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign)
                else [node.target.id] if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                else [node.name] if isinstance(node, ast.FunctionDef) else []
            )
            if keep.intersection(names):
                body.append(node)
        ns: dict = {"DECODE_ROWS": 64, "DECODE_TILE_ROWS": (16, 32, 64)}
        exec(compile(ast.Module(body=body, type_ignores=[]), "gemm.py", "exec"), ns)
        wide_wo = ns["WIDE_DECODE"][(5120, 2048)]
        self.assertEqual(ns["two_step_tile_rows"](192, wide_wo), 96)
        self.assertEqual(ns["two_step_tile_rows"](256, wide_wo), 128)
        self.assertEqual(ns["two_step_tile_rows"](288, wide_wo), 96)
        self.assertEqual(ns["two_step_tile_rows"](384, wide_wo), 128)
        self.assertEqual(ns["two_step_tile_rows"](408, wide_wo), 128)

        ms_src = (ROOT / "packages/spark_ds41/spark_ds41/model/model_state.py").read_text()
        self.assertIn("256, 320, 384", ms_src)

        sched_src = (ROOT / "packages/spark_ds41/spark_ds41/scheduler/mixin.py").read_text()
        sched_tree = ast.parse(sched_src)
        cls_node = next(n for n in sched_tree.body if isinstance(n, ast.ClassDef) and n.name == "SparkSchedulerMixin")
        fn_node = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "_spark_waiting_scan")
        s_ns: dict = {}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "mixin.py", "exec"), s_ns)
        fn = s_ns["_spark_waiting_scan"]
        self.assertEqual(fn(types.SimpleNamespace(_WAITING_SCAN=64, max_num_running_reqs=16)), 64)
        self.assertEqual(fn(types.SimpleNamespace(_WAITING_SCAN=64, max_num_running_reqs=32)), 64)
        self.assertEqual(fn(types.SimpleNamespace(_WAITING_SCAN=64, max_num_running_reqs=64)), 128)

    def test_engram_roce_chunk_rows_slices_tp4_to_tp8_c64_wkv_within_roce_limits(self):
        import os

        engram_src = (ROOT / "packages/spark_ds41/spark_ds41/model/engram.py").read_text()
        engram_tree = ast.parse(engram_src)
        fn_node = next(
            n for n in engram_tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_roce_all_gather_chunk_rows"
        )
        cap_bytes = 4 * 1024 * 1024
        collective_cap = 16 * 1024 * 1024

        def fake_bf16(rows: int, cols: int):
            return types.SimpleNamespace(shape=(rows, cols), numel=lambda: rows * cols, element_size=lambda: 2)

        saved_vllm = sys.modules.get("vllm")
        saved_vllm_dist = sys.modules.get("vllm.distributed")
        try:
            for tp_size, cases in (
                (4, [(192, 6400, 192), (320, 6400, 320), (384, 6400, 192), (408, 6400, 204)]),
                (5, [(408, 5120, 204)]),
                (6, [(408, 4288, 204)]),
                (7, [(408, 3680, 204)]),
                (8, [(408, 3200, 204)]),
            ):
                roce_comm = types.SimpleNamespace(
                    disabled=False,
                    world_size=tp_size,
                    all_gather_max_bytes=cap_bytes,
                    _max_collective_bytes=lambda c=collective_cap: c,
                    should_all_gather=lambda t, dim, ws=tp_size: (
                        t.numel() * t.element_size() <= cap_bytes
                        and ws * t.numel() * t.element_size() <= collective_cap
                    ),
                )
                fake_dist = types.ModuleType("vllm.distributed")
                fake_dist.get_tp_group = lambda rc=roce_comm, ws=tp_size: types.SimpleNamespace(
                    world_size=ws,
                    device_communicator=types.SimpleNamespace(roce_ar_comm=rc),
                )
                fake_vllm = types.ModuleType("vllm")
                fake_vllm.distributed = fake_dist
                sys.modules["vllm"] = fake_vllm
                sys.modules["vllm.distributed"] = fake_dist
                ns: dict = {
                    "os": os,
                    "model_parallel_is_initialized": lambda: True,
                    "get_tensor_model_parallel_world_size": lambda ws=tp_size: ws,
                    "torch": types.SimpleNamespace(Tensor=object),
                }
                exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "engram.py", "exec"), ns)
                chunk_fn = ns["_roce_all_gather_chunk_rows"]
                for rows, cols, expected in cases:
                    step = chunk_fn(fake_bf16(rows, cols), 0)
                    self.assertEqual(step, expected, (tp_size, rows, cols))
                    self.assertLessEqual(step * cols * 2, cap_bytes)
                    self.assertLessEqual(tp_size * step * cols * 2, collective_cap)
        finally:
            if saved_vllm is None:
                sys.modules.pop("vllm", None)
            else:
                sys.modules["vllm"] = saved_vllm
            if saved_vllm_dist is None:
                sys.modules.pop("vllm.distributed", None)
            else:
                sys.modules["vllm.distributed"] = saved_vllm_dist


if __name__ == "__main__":
    unittest.main()

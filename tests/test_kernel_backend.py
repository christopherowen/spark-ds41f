"""The kernel backend policy: TileLang only, with its required sources."""

import argparse
import ast
import contextlib
import copy
import functools
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import spark_ds41f as spark
kernel_backend = spark.kernel_backend
source_labels = spark.source_labels

FLAGS = ("--attention-backend", "--linear-backend", "--moe-backend")


def speculative(cluster: dict) -> dict:
    return json.loads(spark.topology.argument(cluster, "--speculative-config"))


class KernelBackendTest(unittest.TestCase):
    def setUp(self):
        self.nodes = spark.read_json("config/nodes.example.json")
        head = self.nodes["nodes"][0]["management_ip"]
        self.candidate = spark.read_cluster("config/cluster.json", "tp3-triangle")
        self.candidate["distributed"]["master_addr"] = head
        self.candidate_lock = spark.read_json("upstreams.lock.json")

    def ready(self):
        """The candidate, with a copy of its source manifest that the test may edit."""
        lock = copy.deepcopy(self.candidate_lock)
        manifest = copy.deepcopy(spark.read_json(lock["source_manifest"]))
        cluster = copy.deepcopy(self.candidate)
        read = spark.read_json
        patch = mock.patch.object(
            spark, "read_json", lambda path: manifest if path == lock["source_manifest"] else read(path)
        )
        return cluster, lock, manifest, patch

    def errors(self, cluster, lock, nodes=None):
        nodes = nodes or self.nodes
        retired = ([] if spark.topology.transport(cluster) in spark.topology.TRANSPORTS
                   else spark.topology.problems(cluster, nodes))
        return [p for p in spark.local_doctor(cluster, nodes, lock)
                if not isinstance(p, spark.Warn) and p not in retired]

    def test_every_recipe_shape_runs_tilelang(self):
        # One recipe: every shape runs the same image, lock and kernel family.
        lock = spark.read_json("upstreams.lock.json")
        for shape in ("tp3-triangle", "tp3-triangle-4k"):
            with self.subTest(shape=shape):
                cluster = spark.read_cluster("config/cluster.json", shape)
                self.assertNotIn("upstreams_config", cluster)
                self.assertEqual(cluster["promoted_baseline"], lock["generated_from_baseline"])
                cluster["distributed"]["master_addr"] = self.candidate["distributed"]["master_addr"]
                self.assertEqual(cluster["kernel_backend"], "tilelang")
                capabilities = spark.read_json(lock["source_manifest"])["vllm"]["capabilities"]
                if kernel_backend.TILELANG_ONLY in capabilities:
                    self.assertNotIn(kernel_backend.ENVIRONMENT, cluster["environment"])
                else:
                    self.assertEqual(cluster["environment"][kernel_backend.ENVIRONMENT], "tilelang")
                self.assertEqual(kernel_backend.problems(cluster), [])
                self.assertEqual(self.errors(cluster, lock), [])

    def test_promoted_tp4_profile_runs_tilelang(self):
        lock = spark.read_json("upstreams.lock.json")
        nodes = spark.read_json("config/examples/nodes-ring4.json")
        cluster = spark.read_cluster("config/cluster.json", "tp4-ring")
        self.assertEqual(cluster["nodes_config"], "config/nodes-ring4.local.json")
        self.assertNotIn("upstreams_config", cluster)
        self.assertEqual(cluster["promoted_baseline"], lock["generated_from_baseline"])
        cluster["distributed"]["master_addr"] = next(n for n in nodes["nodes"] if n.get("head"))["management_ip"]
        self.assertEqual(cluster["kernel_backend"], "tilelang")
        self.assertEqual(spark.topology.argument(cluster, "--tensor-parallel-size"), "4")
        self.assertEqual(spark.topology.argument(cluster, "--max-model-len"), "1048576")
        self.assertEqual(spark.topology.transport(cluster), "oneshot-ring4")
        self.assertNotIn("--profiler-config", cluster["serve_args"])
        errors = [p for p in spark.local_doctor(cluster, nodes, lock) if not isinstance(p, spark.Warn)]
        self.assertEqual(errors, [])

    def test_default_backend_is_tilelang(self):
        omitted = copy.deepcopy(self.candidate)
        omitted.pop("kernel_backend", None)
        self.assertEqual(kernel_backend.backend(omitted), "tilelang")
        self.assertEqual(kernel_backend.problems(omitted), [])

    def test_tilelang_candidate_passes_doctor(self):
        cluster, lock, _, patch = self.ready()
        with patch:
            self.assertEqual(self.errors(cluster, lock), [])
        self.assertEqual(kernel_backend.backend(cluster), "tilelang")
        for flag in FLAGS:
            self.assertEqual(spark.topology.argument(cluster, flag),
                             kernel_backend.BACKENDS["tilelang"][flag])
        self.assertEqual(speculative(cluster)["attention_backend"], "TILELANG")
        self.assertEqual(spark.topology.argument(cluster, "--load-format"), "direct")

    def test_missing_patch_is_reported_without_crashing(self):
        series = Path(self.candidate_lock["sources"]["vllm"]["patch_series"])
        with tempfile.NamedTemporaryFile("w", dir=ROOT / series.parent, suffix=".series") as handle:
            handle.write((ROOT / series).read_text() + "0099-not-written-yet.patch\n")
            handle.flush()
            lock = copy.deepcopy(self.candidate_lock)
            lock["sources"]["vllm"]["patch_series"] = (series.parent / Path(handle.name).name).as_posix()
            errors = self.errors(self.candidate, lock)
            self.assertTrue(any("missing patch 0099-not-written-yet.patch" in e for e in errors))
            with self.assertRaises(SystemExit) as raised:
                spark.build_inputs(lock)
            self.assertIn("missing patch", str(raised.exception))
            inputs = spark.build_inputs(lock, ["tilelang"])
            self.assertIn("missing_patches", inputs["vllm"])

    def test_a_series_without_the_switch_refuses_its_variable(self):
        cluster, lock, manifest, patch = self.ready()
        if kernel_backend.TILELANG_ONLY not in manifest["vllm"]["capabilities"]:
            manifest["vllm"]["capabilities"].append(kernel_backend.TILELANG_ONLY)
        cluster["environment"][kernel_backend.ENVIRONMENT] = "tilelang"
        with patch:
            errors = self.errors(cluster, lock)
            self.assertTrue(any("is gone from this vLLM series" in e for e in errors), errors)
            cluster["environment"].pop(kernel_backend.ENVIRONMENT)
            self.assertEqual(self.errors(cluster, lock), [])
        for flag in FLAGS:
            changed = copy.deepcopy(cluster)
            spark.topology.set_argument(changed, flag, "triton")
            self.assertTrue(any(flag in e for e in kernel_backend.problems(changed)))

    def test_serving_contract_refuses_retired_settings_only_for_new_sources(self):
        cluster, lock, manifest, _ = self.ready()
        manifest["vllm"]["capabilities"] = [
            c for c in manifest["vllm"]["capabilities"] if c != kernel_backend.SERVING_CONTRACT
        ]
        for name in kernel_backend.RETIRED_SERVING_ENVIRONMENT:
            cluster["environment"].pop(name, None)
        for name in kernel_backend.RETIRED_SERVING_ENVIRONMENT:
            for value in ("0", "1"):
                with self.subTest(name=name, value=value):
                    changed = copy.deepcopy(cluster)
                    changed["environment"][name] = value
                    old_errors = kernel_backend.source_problems(changed, lock, manifest)
                    self.assertFalse(any(name in error for error in old_errors))
                    current = copy.deepcopy(manifest)
                    current["vllm"]["capabilities"].append(kernel_backend.SERVING_CONTRACT)
                    errors = kernel_backend.source_problems(changed, lock, current)
                    self.assertTrue(any(name in error and "retired" in error for error in errors))
                    changed["environment"].pop(name)
                    errors = kernel_backend.source_problems(changed, lock, current)
                    self.assertFalse(any("retired" in error for error in errors))

    def test_missing_capability_fails(self):
        cluster, lock, manifest, patch = self.ready()
        manifest["vllm"]["capabilities"] = []
        cluster["environment"][kernel_backend.ENVIRONMENT] = "tilelang"
        with patch:
            self.assertTrue(any("capability tilelang-kernels" in e for e in self.errors(cluster, lock)))

    def test_missing_or_mismatched_labels_fail(self):
        for name in ("vllm", *kernel_backend.SOURCES):
            for value in (None, "0" * 40):
                with self.subTest(name=name, value=value):
                    cluster, lock, _, patch = self.ready()
                    labels = cluster["container"]["expected_labels"]
                    label = source_labels.key(labels, f"{name}.tree")
                    if value is None:
                        labels.pop(label)
                    else:
                        labels[label] = value
                    with patch:
                        self.assertTrue(any(f".{name}.tree" in e for e in self.errors(cluster, lock)))

    def test_lock_without_tilelang_sources_fails(self):
        cluster, lock, manifest, _ = self.ready()
        stripped_lock = copy.deepcopy(lock)
        for name in kernel_backend.SOURCES:
            stripped_lock["sources"].pop(name, None)
        errors = kernel_backend.source_problems(cluster, stripped_lock, manifest)
        for name in kernel_backend.SOURCES:
            self.assertTrue(any(f"source {name}" in e for e in errors))

    def test_retired_sources_are_not_built_and_their_recorded_trees_are_still_checked(self):
        """A lock written before TileKernels or custom NCCL left the build may still list
        them: the build ignores those entries, and the image trees recorded on pre-removal
        profiles are still checked while new locks without them forbid stale labels."""
        for retired_name in ("tile_kernels", "nccl"):
            with self.subTest(retired=retired_name):
                cluster, lock, manifest, _ = self.ready()
                retired_lock = copy.deepcopy(lock)
                retired_lock["sources"][retired_name] = {"kind": "git", "version": "2.0.0"}
                self.assertNotIn(retired_name, spark.build_projects(retired_lock["sources"]))
                label = source_labels.key(cluster["container"]["expected_labels"], f"{retired_name}.tree")
                manifest[retired_name] = {"expected_tree": "1" * 40}
                cluster["container"]["expected_labels"][label] = "2" * 40
                errors = kernel_backend.source_problems(cluster, retired_lock, manifest)
                self.assertTrue(any(f".{retired_name}.tree" in e for e in errors), errors)
                cluster["container"]["expected_labels"][label] = "1" * 40
                errors = kernel_backend.source_problems(cluster, retired_lock, manifest)
                self.assertFalse(any(f".{retired_name}.tree" in e for e in errors), errors)
                # A lock without the entry asks for no such label.
                current_lock = copy.deepcopy(lock)
                current_lock["sources"].pop(retired_name, None)
                cluster["container"]["expected_labels"].pop(label, None)
                errors = kernel_backend.source_problems(cluster, current_lock, manifest)
                self.assertFalse(any(retired_name in e for e in errors), errors)

    def test_serve_arguments_must_match_the_backend(self):
        for flag in FLAGS:
            with self.subTest(flag=flag):
                cluster = copy.deepcopy(self.candidate)
                spark.topology.set_argument(cluster, flag, "triton")
                self.assertTrue(any(flag in e for e in kernel_backend.problems(cluster)))

    def test_speculative_attention_backend_must_match(self):
        cluster = copy.deepcopy(self.candidate)
        config = speculative(cluster)
        config["attention_backend"] = "TRITON"
        spark.topology.set_argument(cluster, "--speculative-config", json.dumps(config))
        self.assertTrue(any("speculative attention_backend" in e for e in kernel_backend.problems(cluster)))

    def test_environment_must_match_the_backend(self):
        changed = copy.deepcopy(self.candidate)
        changed["environment"][kernel_backend.ENVIRONMENT] = "triton"
        self.assertTrue(any(kernel_backend.ENVIRONMENT in e for e in kernel_backend.problems(changed)))
        cluster, lock, manifest, patch = self.ready()
        manifest["vllm"]["capabilities"] = [
            c for c in manifest["vllm"]["capabilities"] if c != kernel_backend.TILELANG_ONLY
        ]
        cluster["environment"].pop(kernel_backend.ENVIRONMENT, None)
        self.assertEqual(kernel_backend.problems(cluster), [])
        with patch:
            self.assertTrue(any(f"requires {kernel_backend.ENVIRONMENT}=tilelang" in e
                                for e in self.errors(cluster, lock)))
        for value in (None, "/tmp/tilelang", "/cache", "cache/tilelang"):
            with self.subTest(cache=value):
                changed = copy.deepcopy(self.candidate)
                if value is None:
                    changed["environment"].pop(kernel_backend.CACHE_ENVIRONMENT)
                else:
                    changed["environment"][kernel_backend.CACHE_ENVIRONMENT] = value
                self.assertTrue(any(kernel_backend.CACHE_ENVIRONMENT in e for e in kernel_backend.problems(changed)))
        unknown = copy.deepcopy(self.candidate)
        unknown["kernel_backend"] = "triton"
        self.assertTrue(any("unknown kernel_backend" in e for e in kernel_backend.problems(unknown)))

    def test_build_inputs_include_tilelang_and_sparknet(self):
        _, lock, _, patch = self.ready()
        with patch:
            inputs = spark.build_inputs(lock)
        self.assertEqual(spark.build_projects(inputs),
                         (*spark.BUILD_PROJECTS, *kernel_backend.SOURCES, "sparknet"))
        self.assertIn("tilelang-source", spark.build_contexts(inputs))
        self.assertNotIn("tile_kernels-source", spark.build_contexts(inputs))
        self.assertIn("sparknet-source", spark.build_contexts(inputs))

    def test_sparknet_builds_on_the_tilelang_runtime(self):
        cluster, lock, _, _ = self.ready()
        inputs = spark.build_inputs(lock)
        self.assertEqual(spark.build_projects(inputs)[-1], "sparknet")
        self.assertEqual(spark.runtime_stage(inputs), "runtime-tilelang-sparknet")
        without_tilelang = {name: value for name, value in inputs.items() if name not in kernel_backend.SOURCES}
        with self.assertRaises(SystemExit):
            spark.runtime_stage(without_tilelang)
        output = io.StringIO()
        with mock.patch.object(spark, "configuration", return_value=(cluster, self.nodes, lock)), \
                mock.patch.object(spark, "build_problems", return_value=[]), \
                mock.patch.object(spark, "repository_dirty", return_value=""), \
                mock.patch.object(spark, "repository_revision", return_value="0" * 40), \
                contextlib.redirect_stdout(output):
            spark.command_build_image(argparse.Namespace(cluster_config="c.json", tag=None, apply=False))
        for expected in ("RUNTIME_STAGE=runtime-tilelang-sparknet",
                         "--build-context sparknet-source=", "--build-context tilelang-source="):
            self.assertIn(expected, output.getvalue())
        without_kernels = copy.deepcopy(cluster)
        without_kernels["build"] = {"flashinfer_kernels": False}
        output = io.StringIO()
        with mock.patch.object(spark, "configuration", return_value=(without_kernels, self.nodes, lock)), \
                mock.patch.object(spark, "build_problems", return_value=[]), \
                mock.patch.object(spark, "repository_dirty", return_value=""), \
                mock.patch.object(spark, "repository_revision", return_value="0" * 40), \
                contextlib.redirect_stdout(output):
            spark.command_build_image(argparse.Namespace(cluster_config="c.json", tag=None, apply=False))
        self.assertIn("RUNTIME_STAGE=runtime-no-flashinfer-kernels", output.getvalue())
        self.assertEqual(spark.final_stage({"build": {"flashinfer_kernels": True}}, "runtime-tilelang-sparknet"),
                         "runtime-tilelang-sparknet")
        for stage in ("runtime-tilelang", None):
            with self.assertRaises(SystemExit):
                spark.final_stage(without_kernels, stage)
        with self.assertRaises(SystemExit):
            spark.final_stage({"build": {"flashinfer_kernels": "no"}}, "runtime-tilelang-sparknet")
        script = spark.smoke_script(lock)
        compile(script, "smoke", "exec")
        for expected in ("from sparknet.integration.vllm import SparknetOneShotAllReduce", "roce_abi_version()"):
            self.assertIn(expected, script)

    def test_smoke_imports_tilelang_and_the_capability_module(self):
        _, lock, manifest, patch = self.ready()
        with patch:
            script = spark.smoke_script(lock)
            compile(script, "smoke", "exec")
            for expected in ("import spark_ds41\n", "import spark_ds41.tilelang",
                             "import tilelang\n"):
                self.assertIn(expected, script)
            self.assertNotIn("tile_kernels", script)
            legacy_lock = copy.deepcopy(lock)
            legacy_lock["sources"].pop("spark_ds41", None)
            legacy_script = spark.smoke_script(legacy_lock)
            compile(legacy_script, "smoke", "exec")
            self.assertTrue(legacy_script.startswith(spark.SMOKE_SCRIPT))
            for expected in ("import tilelang\n", "import vllm.models.deepseek_v4_1.tilelang"):
                self.assertIn(expected, legacy_script)
            self.assertNotIn("tile_kernels", legacy_script)
            manifest["vllm"]["capabilities"] = []
            self.assertNotIn("deepseek_v4_1.tilelang", spark.smoke_script(legacy_lock))

    def test_expected_labels_mismatch_names_manifest_and_upstreams_config_hint(self):
        cluster, lock, manifest, _ = self.ready()
        cluster.pop("upstreams_config", None)
        labels = cluster["container"]["expected_labels"]
        labels[source_labels.key(labels, "vllm.tree")] = "f" * 40
        errors = kernel_backend.source_problems(cluster, lock, manifest)
        self.assertEqual(len(errors), 1)
        self.assertIn(lock["source_manifest"], errors[0])
        self.assertIn("upstreams_config", errors[0])
        self.assertIn("build prepare --lock", errors[0])
        cluster["upstreams_config"] = "experiments/arm/upstreams.lock.json"
        errors_with_lock = kernel_backend.source_problems(cluster, lock, manifest)
        self.assertEqual(len(errors_with_lock), 1)
        self.assertIn(lock["source_manifest"], errors_with_lock[0])
        self.assertNotIn("upstreams_config lock", errors_with_lock[0])


@functools.lru_cache(maxsize=1)
def _experiment_configs_and_locks() -> tuple[tuple[str, dict], ...]:
    """Experiment JSON dictionaries that could be cluster profiles or upstream locks."""
    skipped_dirs = {"results", "receipts", "bundles", "release-tests", "__pycache__"}
    items: list[tuple[str, dict]] = []
    for dirpath, dirnames, filenames in os.walk(ROOT / "experiments"):
        dirnames[:] = sorted(d for d in dirnames if d not in skipped_dirs)
        for filename in sorted(filenames):
            if not filename.endswith(".json"):
                continue
            path = Path(dirpath) / filename
            try:
                if path.stat().st_size > 65536:
                    continue
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            if '"source_manifest"' not in text and '"container"' not in text:
                continue
            data = json.loads(text)
            if isinstance(data, dict):
                items.append((path.relative_to(ROOT).as_posix(), data))
    return tuple(items)


class TileLangProfileLabelTest(unittest.TestCase):
    HISTORICAL = {
        "experiments/2026-10-03-tilelang-tp4-performance/round2-tilelang.json",
        "experiments/2026-10-03-tilelang-tp4-performance/tilelang.json",
        "experiments/2026-10-04-tilelang-1m/diagnostics/ctx0.json",
        "experiments/2026-10-04-tilelang-1m/diagnostics/seqs12.json",
        "experiments/2026-10-04-tilelang-1m/diagnostics/seqs16-4k.json",
        "experiments/2026-10-04-tilelang-1m/diagnostics/shapes8.json",
        "experiments/2026-10-23-next-release/rc2/cluster.json",
        "experiments/2026-10-23-next-release/rc3/cluster.json",
    }

    def test_tilelang_profiles_expect_their_manifest_trees(self):
        """The launch preflight refuses a TileLang profile whose expected image trees
        differ from its lock's source manifest (an arm generated from a recipe before
        its series changed)."""
        for relative, data in _experiment_configs_and_locks():
            if (data.get("kernel_backend") != "tilelang"
                    or "container" not in data or relative in self.HISTORICAL):
                continue
            lock = spark.read_json(data.get("upstreams_config", "upstreams.lock.json"))
            manifest = spark.read_json(lock["source_manifest"])
            with self.subTest(profile=relative):
                self.assertEqual(kernel_backend.source_problems(data, lock, manifest), [])


class TestModuleEntrypointOrderTest(unittest.TestCase):
    def test_every_test_module_keeps_unittest_main_at_the_end(self):
        """Running a test file directly must execute every TestCase class in the module."""
        self.assertTrue((ROOT / "tests" / "__init__.py").is_file())
        for path in sorted((ROOT / "tests").glob("test_*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            main_indices = [
                index
                for index, node in enumerate(tree.body)
                if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test)
            ]
            with self.subTest(module=path.name):
                self.assertEqual(
                    main_indices,
                    [len(tree.body) - 1],
                    f"{path.name} must have a single `if __name__ == '__main__':` guard at EOF",
                )


if __name__ == "__main__":
    unittest.main()

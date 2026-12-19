"""Release-test selection and the in-image runner's report parsing."""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


release_tests = load("release_tests", ROOT / "scripts/release_tests.py")
reproduce = load("release_test_skips_reproduce",
                 ROOT / "experiments/2026-12-18-release-test-skips/reproduce.py")
# The plugin imports pytest only for its hook decorator; the matching rule is plain Python.
sys.modules.setdefault("pytest", type(sys)("pytest"))
sys.modules["pytest"].hookimpl = getattr(sys.modules["pytest"], "hookimpl",
                                         lambda **kwargs: (lambda function: function))
offline_skip = load("offline_skip", ROOT / "scripts/release_tests/offline_skip.py")
runner = load("release_test_runner", ROOT / "scripts/release_tests/release_test_runner.py")
# deepseek_models installs its hub cache when imported; a missing checkpoint leaves this
# process's environment alone, so the tests call its functions directly.
_named = os.environ.get("DS41F_SNAPSHOT")
os.environ["DS41F_SNAPSHOT"] = "/nonexistent/ds41f-snapshot"
deepseek_models = load("deepseek_models", ROOT / "scripts/release_tests/deepseek_models.py")
if _named is None:
    del os.environ["DS41F_SNAPSHOT"]
else:
    os.environ["DS41F_SNAPSHOT"] = _named


class SelectionTest(unittest.TestCase):
    def test_stack_paths(self):
        for path in ("tests/kernels/test_deepseek_v41_tilelang_rope.py",
                     "tests/v1/worker/test_sparknet_roce_health.py",
                     "tests/v1/worker/test_startup_rendezvous.py"):
            self.assertTrue(release_tests.STACK.search(path), path)
        for path in ("tests/models/multimodal/processing/test_common.py",
                     "tests/v1/core/test_scheduler.py"):
            self.assertFalse(release_tests.STACK.search(path), path)

    def test_seam_mirror_candidates_map_vllm_paths(self):
        mirrors = release_tests.seam_mirror_candidates
        self.assertIn("tests/v1/core/test_scheduler.py", mirrors("vllm/v1/core/sched/scheduler.py"))
        self.assertIn("tests/tokenizers_/test_registry.py", mirrors("vllm/tokenizers/registry.py"))
        self.assertIn("tests/utils_/test_torch_utils.py", mirrors("vllm/utils/torch_utils.py"))
        self.assertIn("tests/v1/worker/test_gpu_model_runner.py", mirrors("vllm/v1/worker/gpu/model_runner.py"))
        self.assertIn("tests/v1/spec_decode/test_rejection_sampler.py",
                      mirrors("vllm/v1/worker/gpu/spec_decode/rejection_sampler.py"))
        self.assertIn("tests/entrypoints/serve/utils/test_api_utils.py",
                      mirrors("vllm/entrypoints/serve/utils/api_utils.py"))
        self.assertEqual(mirrors("README.md"), set())

    def test_package_test_files_discovered_under_spark_ds41(self):
        pkg_files = release_tests.package_test_files()
        self.assertTrue(any(p.startswith("packages/spark_ds41/tests/") for p in pkg_files))
        self.assertIn("packages/spark_ds41/tests/test_weightless.py", pkg_files)


class ClassificationTest(unittest.TestCase):
    CONFIG = {
        "gate": {"tests/v1/worker/test_startup_rendezvous.py": "startup liveness"},
        "periodic": {"tests/kernels/test_deepseek_v41_engram_rows.py": "timing-based"},
        "excluded": {"tests/models/qwen4_exp/*": "a model this deployment does not serve",
                     "tests/v1/worker/test_startup_*": "overlaps the gate entry"},
    }

    def test_each_class_and_unclassified(self):
        classify = release_tests.classify
        self.assertEqual(classify("tests/kernels/test_deepseek_v41_engram_rows.py", self.CONFIG),
                         ["periodic"])
        self.assertEqual(classify("tests/models/qwen4_exp/test_qwen_qsa.py", self.CONFIG),
                         ["excluded"])
        self.assertEqual(classify("tests/v1/core/test_scheduler.py", self.CONFIG), [])
        # A gate file that also matches an exclusion is ambiguous, which check reports.
        self.assertEqual(classify("tests/v1/worker/test_startup_rendezvous.py", self.CONFIG),
                         ["gate", "excluded"])

    def test_config_entries_need_reasons_and_exact_gate_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "c.json"
            for broken in ({"gate": {"tests/a.py": ""}, "periodic": {}, "excluded": {}},
                           {"gate": {"tests/*.py": "glob"}, "periodic": {}, "excluded": {}},
                           {"gate": {}, "periodic": {}},
                           {"gate": {"tests/a.py": "x"}, "periodic": {}, "excluded": {},
                            "deselect": {"tests/b.py::test_x": "not a gate file"}},
                           {"gate": {"tests/a.py": "x"}, "periodic": {}, "excluded": {},
                            "deselect": {"tests/a.py": "a whole file"}}):
                path.write_text(__import__("json").dumps(broken))
                with self.assertRaises(ValueError):
                    release_tests.load_config(path)


class BundleTest(unittest.TestCase):
    def test_o_direct_test_directories_are_on_the_node_cache(self):
        """The Engram rows' and the direct loader's tests read with O_DIRECT, which the
        image's overlay filesystem refuses: their files go under /c, the node's cache."""
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text('{"files": []}')
            release_tests.bundle(str(manifest), "image:tag", str(Path(directory) / "bundle"), "label")
            env = __import__("json").loads((Path(directory) / "bundle" / "candidate.json").read_text())["env"]
        self.assertEqual(env["ENGRAM_ROWS_TEST_DIR"], "/c/engram-rows-test")
        self.assertEqual(env["DIRECT_IO_TEST_DIR"], "/c/direct-io-test")

    def test_served_checkpoint_is_mounted_for_the_deepseek_plugin(self):
        """The bundle mounts the recipe's served checkpoint read-only, as serving does, and
        names its snapshot for deepseek_models.py, which the runner loads."""
        recipe = json.loads((ROOT / "config/cluster.json").read_text())
        profile = recipe["models"][recipe["model"]]
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text('{"files": []}')
            release_tests.bundle(str(manifest), "image:tag", str(Path(directory) / "bundle"), "label")
            bundle = Path(directory) / "bundle"
            candidate = json.loads((bundle / "candidate.json").read_text())
            self.assertTrue((bundle / "deepseek_models.py").is_file())
        mounts = dict((destination, source) for source, destination in candidate["mounts"])
        self.assertEqual(mounts["/b/deepseek_models.py"], "deepseek_models.py")
        self.assertEqual(mounts["/hub"], profile["hub"].replace("{home}", "~"))
        self.assertEqual(candidate["env"]["DS41F_SNAPSHOT"], f"/hub/{profile['snapshot']}")
        self.assertIn("deepseek_models", runner.pytest.__code__.co_consts)

    def test_reference_passes_reads_multi_row_receipts_and_validates_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "previous.jsonl"
            reference.write_text("\n".join([
                json.dumps({"file": "a.py", "passed": 2, "passed_ids": ["a.py::x", "a.py::y"]}),
                json.dumps({"file": "b.py", "passed": 1, "passed_ids": ["b.py::z"]}),
            ]) + "\n")
            self.assertEqual(release_tests.reference_passes(str(reference)),
                             ["a.py::x", "a.py::y", "b.py::z"])
            reference.write_text(json.dumps({"file": "a.py", "passed": 2, "passed_ids": ["a.py::x"]}) + "\n")
            with self.assertRaisesRegex(ValueError, "incomplete passed_ids"):
                release_tests.reference_passes(str(reference))
            reference.write_text("")
            with self.assertRaisesRegex(ValueError, "no passing tests"):
                release_tests.reference_passes(str(reference))


class DeepseekModelsTest(unittest.TestCase):
    def snapshot(self, root: Path) -> Path:
        """A hub entry like the served one: snapshot files linking into blobs."""
        repo = root / "models--deepseek-ai--DeepSeek-V4.1-Flash-1017"
        snapshot = repo / "snapshots" / "1bae0e10"
        (repo / "blobs").mkdir(parents=True)
        snapshot.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
                     "model.safetensors.index.json", "model-00001-of-00048.safetensors"):
            (repo / "blobs" / name).write_text(name)
            (snapshot / name).symlink_to(Path("../../blobs") / name)
        return snapshot

    def test_stand_ins_get_config_and_tokenizer_only(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = self.snapshot(Path(directory) / "hub")
            cache = Path(directory) / "overlay"
            deepseek_models.build_cache(snapshot, cache)
            for repo in deepseek_models.STAND_INS:
                if repo == "deepseek-ai/DeepSeek-V4.1-Flash-1017":
                    continue
                root = deepseek_models.repo_dir(cache, repo)
                self.assertEqual((root / "refs" / "main").read_text(), "1bae0e10")
                files = sorted(p.name for p in (root / "snapshots" / "1bae0e10").iterdir())
                self.assertEqual(files, sorted(deepseek_models.STAND_IN_FILES), repo)
                self.assertEqual((root / "snapshots" / "1bae0e10" / "tokenizer.json").read_text(),
                                 "tokenizer.json")
            served = deepseek_models.repo_dir(cache, deepseek_models.REPO) / "snapshots" / "1bae0e10"
            self.assertEqual(len(list(served.iterdir())), 5)
            self.assertEqual((served / "model-00001-of-00048.safetensors").read_text(),
                             "model-00001-of-00048.safetensors")

    def test_only_deepseek_config_refusals_skip(self):
        refusal = deepseek_models.refusal
        self.assertIn("aligns prefill chunks", refusal(
            "ValueError: aligned prefill chunks need long_prefill_token_threshold (0) plus 16 decode "
            "rows within the 8192-token step budget"))
        self.assertIn("DBO", refusal("ValidationError: Value error, DeepSeek V4.1 Engram does not "
                                     "support DBO or microbatching."))
        self.assertIn("DBO", refusal("ValidationError: Value error, DeepseekV41ForCausalLM Engram does not "
                                     "support DBO or microbatching."))
        self.assertIn("DSpark", refusal("ValidationError: DeepSeek V4.1 has no classic-MTP draft: ..."))
        self.assertIn("TileLang", refusal("ValidationError: Value error, DeepSeek V4.1 requires the tilelang MoE backend"))
        self.assertIn("FP8", refusal("ValidationError: Value error, torch.float32 is not supported for quantization method deepseek_v4_fp8."))
        self.assertIn("multimodal budget", refusal("ValueError: Chunked MM input disabled but max_tokens_per_mm_item (1024) is larger than max_num_batched_tokens (512)."))
        self.assertIn("tokenizer", refusal(
            "ValueError: DeepseekV4VLMultiModalProcessor requires a tokenizer and cannot be "
            "initialized when `skip_tokenizer_init=True`."))
        # A threshold the test did set, and any other failure, stay failures.
        self.assertIsNone(refusal("ValueError: aligned prefill chunks need long_prefill_token_threshold "
                                  "(400) plus 16 decode rows within the 64-token step budget"))
        self.assertIsNone(refusal("AssertionError: assert 2 == 3"))

    def test_snapshot_is_found_in_the_hub_cache_or_named(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = self.snapshot(Path(directory) / "hub")
            saved = {name: os.environ.pop(name, None) for name in ("DS41F_SNAPSHOT", "HF_HUB_CACHE")}
            try:
                os.environ["HF_HUB_CACHE"] = str(Path(directory) / "hub")
                self.assertEqual(deepseek_models.find_snapshot(), snapshot)
                os.environ["DS41F_SNAPSHOT"] = str(Path(directory) / "missing")
                self.assertIsNone(deepseek_models.find_snapshot())
                os.environ["DS41F_SNAPSHOT"] = str(snapshot)
                self.assertEqual(deepseek_models.find_snapshot(), snapshot)
                # When 1214 is also present alongside 1017, find_snapshot() prefers 1214.
                repo_1214 = Path(directory) / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash-1214"
                snap_1214 = repo_1214 / "snapshots" / "8108c1f4"
                snap_1214.mkdir(parents=True)
                (snap_1214 / "config.json").write_text("{}")
                os.environ.pop("DS41F_SNAPSHOT", None)
                self.assertEqual(deepseek_models.find_snapshot(), snap_1214)
            finally:
                for name, value in saved.items():
                    os.environ.pop(name, None)
                    if value is not None:
                        os.environ[name] = value


class OfflineSkipTest(unittest.TestCase):
    def test_only_missing_resources_skip(self):
        missing = offline_skip.missing_resource
        self.assertEqual(missing("ValueError: 1 validation error for ModelConfig\n  Value error, "
                                 "Invalid repository ID or local directory specified: "
                                 "'facebook/opt-125m'."),
                         "Hugging Face facebook/opt-125m (offline)")
        self.assertEqual(missing("ModuleNotFoundError: No module named 'ray'"),
                         "ray (not in the serving image)")
        self.assertEqual(missing("LocalEntryNotFoundError: Cannot find an appropriate cached snapshot"),
                         "Hugging Face download (offline)")
        self.assertIsNone(missing("ValueError: 1 validation error for ModelConfig\n  Value error, "
                                  "max_model_len must be positive"))
        self.assertIsNone(missing("AssertionError: tensors differ"))
        self.assertEqual(missing("ValidationError: 1 validation error for ParallelConfig\n  Value error, "
                                 "World size (4) is larger than the number of available GPUs (1) in this node."),
                         "4 GPUs (the node has 1)")


class RunnerReportTest(unittest.TestCase):
    def test_junit_outcomes_by_file(self):
        xml = """<testsuites><testsuite>
          <testcase classname="tests.test_a" file="tests/test_a.py" name="test_ok" time="0.5"/>
          <testcase classname="tests.test_a" file="tests/test_a.py" name="test_bad" time="1.0">
            <failure message="AssertionError: no&#10;more">trace</failure></testcase>
          <testcase classname="tests.test_b" name="test_skip" time="0"><skipped message="needs 2 GPUs"/></testcase>
          <testcase classname="tests.test_c" name="" time="0"><error message="collection failed"/></testcase>
        </testsuite></testsuites>"""
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "r.xml"
            report.write_text(xml)
            found = runner.outcomes(report)
        self.assertEqual(sorted(found), ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py"])
        summary = runner.summarize("tests/test_a.py", found["tests/test_a.py"], 1.5)
        self.assertEqual((summary["status"], summary["passed"], summary["failed"]), ("fail", 1, 1))
        self.assertEqual(summary["failures"][0]["message"], "AssertionError: no")
        skipped = runner.summarize("tests/test_b.py", found["tests/test_b.py"], 0)
        self.assertEqual(skipped["status"], "all skipped")
        self.assertEqual(skipped["skips"], [{"id": "tests/test_b.py::test_skip", "reason": "needs 2 GPUs"}])
        self.assertEqual(found["tests/test_c.py"][0]["outcome"], "error")

    def run_gate(self, files, xml, code=0, retry=False, reference=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in files:
                path = path.removeprefix(runner.PKG_PREFIX)
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).touch()
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"files": files}))
            if reference is not None:
                prior = root / "previous.jsonl"
                prior.write_text(json.dumps(reference) + "\n")
                release_tests.bundle(str(manifest), "image:tag", str(root / "bundle"), "gate", str(prior))
                manifest = root / "bundle/manifest.json"
            report = root / "report.xml"
            report.write_text(f"<testsuite>{xml}</testsuite>")
            runs = [("timeout", report, 10, "")] if retry else []
            runs.append((code, report, 1, ""))
            output = io.StringIO()
            with mock.patch.object(runner, "BASETEMP", str(root / "tmp")), \
                    mock.patch.object(runner, "root_for_group", return_value=root), \
                    mock.patch.object(runner, "pytest", side_effect=runs), contextlib.redirect_stdout(output):
                status = runner.main(str(manifest), str(root))
            rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
            return status, rows, output.getvalue().splitlines()

    def test_passing_file_cannot_hide_an_empty_or_skipped_file(self):
        passed = '<testcase file="a.py" name="test_ok"/>'
        skipped = '<testcase file="b.py" name="test_skip"><skipped message="offline"/></testcase>'
        for extra, reason in (("", "no tests"), (skipped, "all skipped")):
            with self.subTest(reason=reason):
                status, rows, lines = self.run_gate(["a.py", "b.py"], passed + extra)
                self.assertEqual(status, 1)
                self.assertEqual(rows[1]["status"], reason)
                self.assertIn(f"ERROR b.py - {reason}", lines)

    def test_no_tests_and_empty_manifest_fail(self):
        for files in ([], ["a.py"]):
            with self.subTest(files=files):
                status, _, lines = self.run_gate(files, "", code=5)
                self.assertEqual(status, 1)
                self.assertEqual(lines[-1], "no tests ran")

    def test_retry_keeps_skip_reason_and_fails_file(self):
        xml = '<testcase file="a.py" name="test_one"><skipped>missing module</skipped></testcase>'
        status, rows, lines = self.run_gate(["packages/spark_ds41/a.py"], xml, retry=True)
        self.assertEqual(status, 1)
        self.assertIn("ERROR packages/spark_ds41/a.py - all skipped", lines)
        self.assertEqual(rows[0]["skips"], [
            {"id": "packages/spark_ds41/a.py::test_one", "reason": "missing module"}])

    def test_reports_only_previous_passes_that_now_skip(self):
        xml = """<testcase file="a.py" classname="a.A" name="test_x[1]"/>
                 <testcase file="a.py" classname="a.B" name="test_x[1]"/>
                 <testcase file="a.py" name="test_old"><skipped message="offline"/></testcase>"""
        status, rows, _ = self.run_gate(["a.py"], xml)
        self.assertEqual(status, 0)
        current = xml.replace('classname="a.B" name="test_x[1]"/>',
                              'classname="a.B" name="test_x[1]"><skipped message="no GPU"/></testcase>')
        status, rows, lines = self.run_gate(["a.py"], current, reference=rows[0])
        self.assertEqual(status, 0)
        self.assertEqual(rows[0]["passed_ids"], ["a.py::A::test_x[1]"])
        self.assertEqual(rows[0]["skipped"], 2)
        marker = next(line for line in lines if line.startswith("RELEASE_TEST_NEW_SKIPS "))
        self.assertEqual(json.loads(marker.removeprefix("RELEASE_TEST_NEW_SKIPS ")),
                         [{"id": "a.py::B::test_x[1]", "reason": "no GPU"}])

    @unittest.skipUnless(os.name == "posix", "lab module imports POSIX-only modules")
    def test_suite_verdict_reads_new_skips_and_ignores_bad_marker(self):
        from spark_ds41f import lab
        verdict = lab.suite_verdict([
            "RELEASE_TEST_NEW_SKIPS " + json.dumps([{"id": "a.py::B::test_x[1]", "reason": "no GPU"}]),
            "1 passed",
        ])
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["new_skips"], [{"id": "a.py::B::test_x[1]", "reason": "no GPU"}])
        malformed = lab.suite_verdict(["RELEASE_TEST_NEW_SKIPS not-json", "1 passed"])
        self.assertTrue(malformed["passed"])
        self.assertNotIn("new_skips", malformed)

    def test_windows_report_paths_use_manifest_separators(self):
        xml = r'<testcase file="tests\test_a.py" classname="tests.test_a" name="test_ok"/>'
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "r.xml"
            report.write_text(f"<testsuite>{xml}</testsuite>")
            found = runner.outcomes(report)
        self.assertEqual(list(found), ["tests/test_a.py"])
        self.assertEqual(found["tests/test_a.py"][0]["id"], "tests/test_a.py::test_ok")

    def test_inherited_tests_are_attributed_to_the_selected_file(self):
        xml = """<testcase classname="test_selected.TestBase" name="test_inherited" file="base_mod.py"/>
                 <testcase classname="test_selected.TestSelected" name="test_inherited" file="base_mod.py"/>"""
        status, rows, _ = self.run_gate(["test_selected.py"], xml)
        self.assertEqual(status, 0)
        self.assertEqual(rows[0]["status"], "ok")
        self.assertEqual(rows[0]["passed_ids"], [
            "test_selected.py::TestBase::test_inherited",
            "test_selected.py::TestSelected::test_inherited"])

    def test_inherited_failure_is_attributed_to_the_selected_file(self):
        xml = """<testcase classname="test_selected.TestBase" name="test_inherited" file="base_mod.py">
                   <failure message="AssertionError: inherited failure">trace</failure></testcase>"""
        status, rows, lines = self.run_gate(["test_selected.py"], xml)
        self.assertEqual(status, 1)
        self.assertEqual(rows[0]["status"], "fail")
        self.assertEqual(rows[0]["failures"], [{
            "id": "test_selected.py::TestBase::test_inherited",
            "outcome": "failed", "message": "AssertionError: inherited failure"}])
        self.assertIn("FAILED test_selected.py::TestBase::test_inherited - "
                      "AssertionError: inherited failure", lines)

    def test_nested_classnames_use_the_collected_module_under_a_prefix(self):
        xml = """<testcase classname="tests.test_nested.TestOuter.TestInner"
                   name="test_deep" file="base_mod.py"/>"""
        status, rows, _ = self.run_gate(["packages/spark_ds41/tests/test_nested.py"], xml)
        self.assertEqual(status, 0)
        self.assertEqual(rows[0]["file"], "packages/spark_ds41/tests/test_nested.py")
        self.assertEqual(rows[0]["passed_ids"], [
            "packages/spark_ds41/tests/test_nested.py::TestOuter::TestInner::test_deep"])

    def test_legacy_counts_are_not_test_ids(self):
        with self.assertRaisesRegex(ValueError, "passed_ids"):
            self.run_gate(["a.py"], "", reference={"file": "a.py", "passed": 1})

    def test_collection_skip_keeps_reason_and_identifies_affected_reference_tests(self):
        cases = [
            ("could not import dependency", "could not import dependency"),
            ('''('C:\\\\work\\\\test_module.py', 2, "Skipped: could not import 'missing_dep': No module named 'missing_dep'")''',
             "Skipped: could not import 'missing_dep': No module named 'missing_dep'"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                xml = f"""<testcase classname="" file="a.py" name="a">
                    <skipped message="collection skipped">{text}</skipped></testcase>"""
                status, rows, _ = self.run_gate(["a.py"], xml, code=5)
                self.assertEqual(status, 1)
                self.assertEqual(rows[0]["skips"], [{"id": "a.py", "reason": expected}])
                self.assertEqual(runner.newly_skipped(rows, ["a.py::test_x", "b.py::test_y"]), [
                    {"id": "a.py::test_x", "reason": expected, "collection": True}])


class ReproduceHelperTest(unittest.TestCase):
    def fake_pytest(self, root: Path) -> Path:
        pytest_dir = root / "pytest842"
        (pytest_dir / "pytest").mkdir(parents=True)
        return pytest_dir

    def test_default_temp_location_is_validated_before_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            repo = root / "repo"
            repo.mkdir()
            tempdir = repo / "tmp"
            tempdir.mkdir()
            pytest_dir = self.fake_pytest(root)
            saved_tempdir = tempfile.tempdir
            saved_tmpdir = os.environ.get("TMPDIR")
            os.environ["TMPDIR"] = str(tempdir)
            tempfile.tempdir = None
            try:
                with mock.patch.object(reproduce, "REPO", repo):
                    status = reproduce.main([str(pytest_dir)])
            finally:
                tempfile.tempdir = saved_tempdir
                if saved_tmpdir is None:
                    os.environ.pop("TMPDIR", None)
                else:
                    os.environ["TMPDIR"] = saved_tmpdir
            self.assertEqual(status, 2)
            self.assertEqual(list(tempdir.iterdir()), [])

    def test_cleanup_cannot_remove_a_nested_checkout(self):
        for name in ("out-original", "out-revised", "basetemp-original", "basetemp-revised",
                     "sibling"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                work = Path(directory).resolve()
                repo = work / name / "checkout"
                repo.mkdir(parents=True)
                pytest_dir = self.fake_pytest(work)
                with mock.patch.object(reproduce, "REPO", repo), \
                        mock.patch.object(reproduce.subprocess, "run") as git, \
                        mock.patch.object(reproduce, "run") as run:
                    git.return_value.stdout = ""
                    status = reproduce.main([str(pytest_dir), str(work)])
                if name == "sibling":
                    self.assertEqual(status, 0)
                    self.assertEqual(run.call_count, 2)
                else:
                    self.assertEqual(status, 2)
                    self.assertFalse((work / "fixture").exists())
                    git.assert_not_called()
                    run.assert_not_called()

    def test_symlinked_write_destinations_are_rejected(self):
        for case in ("fixture", "fixture_file", "original_runner"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                repo = root / "repo"
                repo.mkdir()
                target = repo / "target.txt"
                target.write_text("keep", encoding="utf-8")
                pytest_dir = self.fake_pytest(root)
                work = root / "work"
                work.mkdir()
                fixture = work / "fixture"
                if case == "fixture":
                    fixture.symlink_to(repo, target_is_directory=True)
                else:
                    fixture.mkdir()
                    if case == "fixture_file":
                        (fixture / "test_pass.py").symlink_to(target)
                    else:
                        (work / "original_runner.py").symlink_to(target)
                with mock.patch.object(reproduce, "REPO", repo):
                    status = reproduce.main([str(pytest_dir), str(work)])
                self.assertEqual(status, 2)
                self.assertEqual(target.read_text(encoding="utf-8"), "keep")
                self.assertEqual(sorted(p.name for p in repo.iterdir()), ["target.txt"])


if __name__ == "__main__":
    unittest.main()

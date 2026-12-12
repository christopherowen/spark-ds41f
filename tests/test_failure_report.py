"""A user can attach report lines without attaching a private invocation or logs."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import spark_ds41f as spark
from spark_ds41f import failure_report

PROFILE = "experiments/2026-10-26-spark-ds41f-candidate/candidate-82/tp4.json"


class FailureReportTest(unittest.TestCase):
    def setUp(self):
        self.err = io.StringIO()
        redirect = contextlib.redirect_stderr(self.err)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def report(self):
        line, = self.err.getvalue().splitlines()
        self.assertTrue(line.startswith("spark report "))
        self.assertNotIn("private", line)
        return json.loads(line.removeprefix("spark report "))

    def test_command_error_has_recipe_without_paths_nodes_or_arguments(self):
        cluster = spark.read_cluster(PROFILE)
        cluster["environment"]["PASSWORD"] = "private"
        cluster["serve_args"].extend(["--api-key", "private"])
        with (mock.patch.object(spark, "command_cluster_start", return_value=17),
              mock.patch.object(failure_report.config, "configuration",
                                return_value=(cluster, {"nodes": ["private"]}, {})),
              mock.patch.object(spark, "run_ssh") as remote):
            code = spark.main(["--cluster-config", "private", "cluster", "start", "--apply"])
            remote.assert_not_called()
        self.assertEqual(code, 17)
        data = self.report()
        self.assertEqual((data["operation"], data["mode"], data["exit"]), ("cluster start", "apply", 17))
        profile = data["profile"]
        self.assertEqual((profile["shape"], profile["tp"]), ("tp4-ring", 4))
        self.assertGreater(profile["kv_bytes"], 0)
        self.assertRegex(profile["image"], r"^spark-ds41f:candidate-82-r\d+$")
        for key in ("spark_ds41_tree", "vllm_tree"):
            self.assertRegex(profile[key], r"^[0-9a-f]{12}$")

    def test_system_exit_and_unresolved_profile(self):
        with self.assertRaisesRegex(SystemExit, "private"):
            spark.main(["--cluster-config", "private", "doctor", "--live"])
        data = self.report()
        self.assertEqual((data["exception"], data["exit"], data["profile"]), ("SystemExit", 1, "unresolved"))
        self.assertTrue(data["live"])

    def test_partial_transfer_reports_rank_and_reason_without_host(self):
        args = spark.parser().parse_args(["cluster", "sync", "--apply"])
        node = {"name": "private", "rank": 2}
        config = ({"container": {"image": "candidate"}}, {"nodes": [node]}, {})
        result = subprocess.CompletedProcess([], 255, "", "ssh: Could not resolve hostname private")
        with (mock.patch.object(spark, "repository_revision", return_value="abc"),
              mock.patch.object(spark, "configuration", return_value=config),
              mock.patch.object(spark, "image_copies", return_value=({}, None, [node])),
              mock.patch.object(spark, "transfer_target", return_value="private"),
              mock.patch.object(spark.subprocess, "run", return_value=result),
              contextlib.redirect_stderr(io.StringIO()) as local):
            self.assertEqual(spark.sync_image(args, "abc", PROFILE), 1)
        self.assertIn("transfer_host", local.getvalue())
        self.assertIn("exit=255", local.getvalue())
        failure_report.report(args, 1)
        data = self.report()
        self.assertEqual((data["rank"], data["stage"]), (2, "image transfer"))
        self.assertEqual(data["signal"], "Could not resolve hostname")

    def test_no_collection_on_success(self):
        with (mock.patch.object(spark, "command_status", return_value=0),
              mock.patch.object(failure_report, "report") as report):
            self.assertEqual(spark.main(["status"]), 0)
            report.assert_not_called()
        self.assertFalse(self.err.getvalue())

    def test_failed_collection_preserves_original_exception(self):
        with (mock.patch.object(spark, "command_status", side_effect=ValueError("private")),
              mock.patch.object(failure_report, "report", side_effect=SystemExit("report failed")),
              self.assertRaisesRegex(ValueError, "private")):
            spark.main(["status"])

    def test_private_logs_and_public_rank_report(self):
        digest = "sha256:" + "a" * 64
        state = subprocess.CompletedProcess([], 0, stdout=(
            "state=exited exit=137 oom=true finished=2026-12-12T10:00:00Z "
            f"image_id={digest} unexpected=private"), stderr="")
        logs = subprocess.CompletedProcess([], 0, stdout="private CUDA out of memory\n", stderr="private")
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(spark, "ROOT", Path(tmp)),
              mock.patch.object(spark, "run_ssh", return_value=state) as inspect,
              mock.patch.object(spark, "remote_shell", return_value=logs)):
            dest = spark.preserve_failed_start_logs(
                {"container": {"name": "private"}}, {}, [{"rank": 2, "name": "private"}])
            self.assertEqual(dest.parent, Path(tmp) / "results/private/failed-starts")
            self.assertEqual(dest.stat().st_mode & 0o777, 0o700)
            self.assertIn("private", (dest / "rank-2.log").read_text())
            self.assertIn("--format", inspect.call_args.args)
            self.assertNotIn(".Config", inspect.call_args.args[-2])
        record = self.report()
        self.assertEqual(record["rank"], 2)
        self.assertEqual(record["signals"], ["CUDA out of memory"])
        self.assertEqual((record["exit"], record["oom"], record["image_id"]), ("137", "true", digest))

    def test_shared_memory_launch_failure_reports_bytes_without_raw_trace(self):
        state = subprocess.CompletedProcess([], 0, "state=exited exit=1 oom=false", "")
        trace = ("private path in __tvm_ffi_sparse_mla\n"
                 "tvm.error.InternalError: Failed to set the allowed dynamic shared memory "
                 "size to 103744\nprivate")
        failure_report.rank_report(1, state, subprocess.CompletedProcess([], 0, "", trace))
        data = self.report()
        self.assertEqual(data["dynamic_shared_bytes"], 103744)
        self.assertEqual(data["kernel"], "sparse_mla")
        self.assertEqual(data["signals"], ["Failed to set the allowed dynamic shared memory size"])

    def test_unbounded_shared_memory_value_and_unknown_kernel_are_omitted(self):
        state = subprocess.CompletedProcess([], 0, "", "")
        trace = ("in __tvm_ffi_private\n"
                 "Failed to set the allowed dynamic shared memory size to 1234567890")
        failure_report.rank_report(1, state, subprocess.CompletedProcess([], 0, trace, ""))
        data = self.report()
        self.assertNotIn("dynamic_shared_bytes", data)
        self.assertNotIn("kernel", data)

    def test_stopped_container_reports_exit_zero_and_guard_failure(self):
        node = {"rank": 0, "name": "head", "head": True}
        config = ({"container": {"name": "svc"}}, {"nodes": [node]}, {})
        results = [subprocess.CompletedProcess([], code, stdout=value, stderr="")
                   for code, value in [(0, ""), (3, "failed"), (0, "state=exited exit=0 oom=false")]]
        with (mock.patch.object(spark, "configuration", return_value=config),
              mock.patch.object(spark, "run_ssh", side_effect=results),
              contextlib.redirect_stdout(io.StringIO()) as out):
            self.assertEqual(spark.command_status(None), 1)
        for part in ("rank=0", "exit=0", "oom=false", "memguard=failed"):
            self.assertIn(part, out.getvalue())
        self.assertIn("journalctl -t spark-memguard", self.err.getvalue())


if __name__ == "__main__":
    unittest.main()

"""The independent watcher never runs recovery. Recovery is an explicit single operation."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spark_ds41f import model_watch as monitor
from spark_ds41f import model_recovery as recovery
from spark_ds41f import lab, cluster


class WatchTests(unittest.TestCase):
    def test_expected_model(self):
        for body, up in [(b'{"data":[{"id":"stock"}]}', True), (b'{"data":[{"id":"other"}]}', False),
                         (b"[]", False), (b"{}", False), (b"partial", False)]:
            with mock.patch.object(monitor.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(body)):
                self.assertEqual(monitor.failure("http://x", "stock", 1) is None, up)
        with mock.patch.object(monitor.urllib.request, "urlopen", side_effect=TimeoutError):
            self.assertEqual(monitor.failure("http://x", "stock", 1), "TimeoutError")

    def test_an_engine_that_died_behind_its_api(self):
        def urlopen(url, timeout):
            if url.endswith("/health"):
                raise monitor.urllib.error.HTTPError(url, 503, "dead", {}, None)
            return io.BytesIO(b'{"data":[{"id":"stock"}]}')

        with mock.patch.object(monitor.urllib.request, "urlopen", side_effect=urlopen):
            self.assertEqual(monitor.failure("http://x", "stock", 1), "HTTP 503")

    def test_reset_trip_and_recovery(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(monitor.time, "sleep"), \
                mock.patch.object(monitor, "failure") as probe:
            state = Path(d) / "status.json"
            probe.side_effect = ["x", None, "x", "x", None]
            self.assertEqual(monitor.watch("x", "stock", 1, 1, 2, state, samples=5), 1)
            self.assertEqual(probe.call_count, 4)
            self.assertEqual(json.loads(state.read_text())["status"], "down")
            probe.side_effect = ["x", "x", None]
            self.assertEqual(monitor.watch("x", "stock", 1, 1, 2, state, samples=3, continuous=True), 0)
            self.assertEqual(json.loads(state.read_text())["status"], "up")

    def test_http_failure_omits_request_details(self):
        error = monitor.urllib.error.HTTPError("http://x/private", 503, "private", {}, None)
        with mock.patch.object(monitor.urllib.request, "urlopen", side_effect=error):
            self.assertEqual(monitor.failure("http://x", "stock", 1), "HTTP 503")


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("HOLD", "REQUEST", "LEGACY_HOLD", "LEGACY_REQUEST", "HOLD_LOCK"):
            self.patch(lab, name, Path(tmp.name) / name)
        self.node = dict(name="testhead", head=True, rank=0)
        self.nodes = dict(nodes=[self.node, dict(name="other", head=False, rank=1)])
        self.config = dict(container=dict(image="production", name="engine"))
        self.patch(lab, "production_configuration", mock.Mock(return_value=(self.config, self.nodes, {})))
        self.patch(lab, "published_problems", mock.Mock(return_value=[]))
        self.patch(cluster, "repository_dirty", mock.Mock(return_value=""))
        self.patch(cluster, "expected_command", mock.Mock(return_value=[]))
        self.patch(recovery.socket, "gethostname", mock.Mock(return_value="testhead"))
        self.remote = self.patch(cluster, "run_ssh", mock.Mock(return_value=mock.Mock(returncode=0)))
        self.patch(monitor, "failure", mock.Mock(return_value="offline"))
        self.item = dict(Id="old", State=dict(Status="exited", ExitCode=0, Running=False),
                         Config=dict(Image="production", Cmd=[],
                                     Labels={cluster.PROFILE_LABEL: cluster.DEFAULT_CLUSTER_CONFIG}))
        self.patch(recovery.subprocess, "check_output",
                   mock.Mock(side_effect=lambda *a, **k: json.dumps([self.item])))
        self.patch(lab, "production_live", mock.Mock(return_value=True))
        self.plan = ["live:    stopped: same image", "shape:   unchanged", "preflight: clean"]
        self.cli = self.patch(lab, "spark_cli", mock.Mock(side_effect=self.command))

    def patch(self, obj, key, value):
        patch = mock.patch.object(obj, key, value)
        self.addCleanup(patch.stop)
        return patch.start()

    def command(self, *args, capture=None):
        if capture is not None:
            capture.extend(self.plan)
        else:
            self.assertTrue(lab.HOLD.exists())
            self.assertEqual(args, ("--cluster-config", "config/cluster.json",
                                    "cluster", "start", "--replace", "--apply"))
        return 0

    def test_plan_and_explicit_recovery(self):
        recovery.recover()
        self.assertEqual(self.cli.call_count, 1)
        self.assertNotIn("--apply", self.cli.call_args.args)
        recovery.recover(True)
        self.assertEqual(self.cli.call_count, 3)
        self.assertFalse(lab.HOLD.exists())

    def test_blocked(self):
        for file in (lab.HOLD, lab.REQUEST, lab.LEGACY_REQUEST):
            file.write_text("{}")
            with self.assertRaises(RuntimeError):
                recovery.recover(True)
            file.unlink()
        self.remote.return_value.returncode = 1
        with self.assertRaises(RuntimeError):
            recovery.recover(True)
        self.remote.return_value.returncode = 0
        for field, value in [("ExitCode", 1), ("Running", True), ("OOMKilled", True)]:
            with mock.patch.dict(self.item["State"], {field: value}), self.assertRaises(RuntimeError):
                recovery.recover(True)
        with mock.patch.dict(self.item["Config"], Image="candidate"), self.assertRaises(RuntimeError):
            recovery.recover(True)
        with mock.patch.object(monitor, "failure", return_value=None), self.assertRaises(RuntimeError):
            recovery.recover(True)
        self.cli.assert_not_called()

    def test_identifies_mismatch_without_exposing_arguments(self):
        self.item["Config"].update(Image="private", Cmd=["--nnodes", "4", "private"])
        self.item["State"].update(ExitCode=137, OOMKilled=True)
        with self.assertRaises(RuntimeError) as error:
            recovery.recover(True)
        for field in ("exit=137", "oom=True", "image differs", "shape differs in nodes"):
            self.assertIn(field, str(error.exception))
        self.assertNotIn("private", str(error.exception))
        self.cli.assert_not_called()

    def test_unsafe_plan_and_failed_restore(self):
        self.plan[1] = "shape: CHANGES tp"
        with self.assertRaises(RuntimeError):
            recovery.recover(True)
        self.assertFalse(lab.HOLD.exists())
        self.plan[1] = "shape: unchanged"
        lab.production_live.return_value = False
        with self.assertRaises(RuntimeError):
            recovery.recover(True)
        self.assertTrue(lab.HOLD.exists())
        self.assertEqual(self.cli.call_count, 3)


if __name__ == "__main__":
    unittest.main()

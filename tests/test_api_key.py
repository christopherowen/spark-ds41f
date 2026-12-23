"""The site's API key: read from config/site.json, given to the server, sent by our own
clients, and in no command line, plan or finding."""

import argparse
import contextlib
import http.server
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import spark_ds41f as spark  # noqa: E402
from spark_ds41f import api_key, lab, model_watch  # noqa: E402

recipe = spark.cluster_recipe
KEY = "sk-it's\"a\\$test`key"
NODES = {"ssh_user": "u", "nodes": [{"name": "dgx1", "rank": 0, "head": True},
                                    {"name": "dgx2", "rank": 1, "head": False}]}


def site(directory: str, key: object) -> Path:
    root = Path(directory)
    (root / "config").mkdir(exist_ok=True)
    (root / recipe.SITE_FILE).write_text(json.dumps(
        {"shape": "tp4-ring", "set": {"host": {"fan_control": False}, "server": {"api_key": key}}}))
    return root


def with_key(key: str):
    return mock.patch.object(recipe, "site_api_key", return_value=key)


class SettingTest(unittest.TestCase):
    def test_the_default_accepts_any_key(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(recipe.site_api_key(Path(directory)), "")
            self.assertEqual(recipe.site_api_key(site(directory, "")), "")
            (Path(directory) / recipe.SITE_FILE).write_text('{"shape": "tp4-ring"}')
            self.assertEqual(recipe.site_api_key(Path(directory)), "")

    def test_a_key_is_read_and_stays_out_of_the_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = site(directory, KEY)
            self.assertEqual(recipe.site_api_key(root), KEY)
            self.assertEqual(recipe.site_settings(root), {"host": {"fan_control": False}})

    def test_a_key_no_header_can_carry_is_refused_without_printing_it(self):
        for bad in ("two words", "line\nbreak", "schlüssel", 12345678, None, ["secret-list"]):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(SystemExit) as refused:
                    recipe.site_api_key(site(directory, bad))
                self.assertIn("set.server.api_key", str(refused.exception))
                self.assertNotIn(str(bad), str(refused.exception))


class ServerTest(unittest.TestCase):
    CLUSTER = {
        "container": {"name": "c", "image": "img", "docker_run_args": ["--network=host"], "mounts": []},
        "deployment": {"launch_enabled": True}, "host": {},
    }

    def start(self, key: str, **options):
        calls, out = [], io.StringIO()

        def run_ssh(_nodes, node, *argv, **kwargs):
            calls.append((node["name"], argv, kwargs))
            return subprocess.CompletedProcess(argv, 0, "cid\n", "")

        args = argparse.Namespace(apply=True, cluster_config="config/cluster.json", replace=False, remove=False,
                                  parallel=False, change_shape=False, verbose=False, unqualified_shape=False)
        vars(args).update(options)
        with (with_key(key),
              mock.patch.object(spark, "configuration", return_value=(self.CLUSTER, NODES, {})),
              mock.patch.object(spark, "expected_command", return_value=["/models", "--port", "8000"]),
              mock.patch.object(spark, "expected_environment", return_value={"A": "1"}),
              mock.patch.object(spark, "live_engine", return_value=None),
              mock.patch.object(spark, "start_findings", return_value=[]),
              mock.patch.object(spark, "stop_memguard"), mock.patch.object(spark, "start_memguard"),
              mock.patch.object(spark, "start_memguards"),
              mock.patch.object(spark, "memguard_is_active", side_effect=[False, False, True, True]),
              mock.patch.object(spark, "defragment_buddy_memory"), mock.patch.object(spark, "wait_for_api"),
              mock.patch.object(spark, "run_ssh", side_effect=run_ssh), contextlib.redirect_stdout(out)):
            self.assertEqual(spark.start_cluster(args, self.CLUSTER, NODES, {}), 0)
        return {name: (argv, kwargs) for name, argv, kwargs in calls}, out.getvalue()

    def test_the_head_gets_the_key_on_standard_input_only(self):
        launched, printed = self.start(KEY)
        argv, kwargs = launched["dgx1"]
        self.assertEqual(kwargs, {"stdin": KEY + "\n"})
        self.assertEqual(argv[:4], spark.API_KEY_FROM_STDIN)
        self.assertEqual(argv[argv.index("VLLM_API_KEY") - 1], "--env")
        self.assertNotIn("VLLM_API_KEY", launched["dgx2"][0])
        self.assertEqual(launched["dgx2"][1], {})
        self.assertNotIn(KEY, repr([argv for argv, _ in launched.values()]) + printed)
        self.assertIn("clients must send the one in config/site.json", printed)

    def test_without_a_key_the_launch_is_what_it_was(self):
        launched, printed = self.start("")
        for argv, kwargs in launched.values():
            self.assertEqual((argv[:2], kwargs), (("docker", "run"), {}))
            self.assertNotIn("VLLM_API_KEY", argv)
        self.assertIn("none, any is accepted", printed)

    def test_a_plan_names_the_variable_and_not_the_key(self):
        _, printed = self.start(KEY, apply=False, verbose=True)
        self.assertEqual(printed.count("--env VLLM_API_KEY "), 1)
        self.assertNotIn(KEY, printed)

    def test_the_shell_hands_the_key_on_unchanged(self):
        result = subprocess.run([*spark.API_KEY_FROM_STDIN, sys.executable, "-c",
                                 "import os, sys; print(os.environ['VLLM_API_KEY'], sys.argv[1:])", "a b"],
                                input=KEY + "\n", text=True, capture_output=True)
        self.assertEqual(result.stdout, f"{KEY} ['a b']\n")

    def test_a_server_that_asks_for_a_key_is_up(self):
        def curl(code, error=""):
            return subprocess.CompletedProcess([], code, "", error)
        refused = "curl: (22) The requested URL returned error: "
        self.assertTrue(spark.api_answered(curl(0)))
        self.assertTrue(spark.api_answered(curl(22, refused + "401")))
        self.assertTrue(spark.api_answered(curl(22, refused + "401 Unauthorized")))
        self.assertFalse(spark.api_answered(curl(22, refused + "503")))
        self.assertFalse(spark.api_answered(curl(7, "Failed to connect to 127.0.0.1 port 4010")))

    def test_the_comparison_with_the_running_server_never_prints_a_key(self):
        running = ["A=1", f"VLLM_API_KEY={KEY}"]
        self.assertEqual(spark.environment_problems("dgx1", {"A": "1"}, running, []), [])
        self.assertEqual(spark.api_key_problems("dgx1", running, KEY), [])
        self.assertEqual(spark.api_key_problems("dgx1", ["A=1"], ""), [])
        for actual, wanted, says in ((["A=1"], KEY, "accepts any API key"), (running, "", "sets none"),
                                     (running, "other-key", "another API key")):
            problem, = spark.api_key_problems("dgx1", actual, wanted)
            self.assertIn(says, problem)
            self.assertNotIn(KEY, problem)
            self.assertNotIn("other-key", problem)

    def test_a_synced_site_file_is_readable_by_its_user_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "site.json")
            path.write_text("old")
            Path(f"{path}.tmp").write_text("left over")
            for private, mode in ((True, 0o600), (False, 0o644)):
                with mock.patch.object(spark.subprocess, "run") as run:
                    spark.write_remote_file(NODES, NODES["nodes"][0], str(path), KEY, private=private)
                old = os.umask(0o022)
                try:
                    subprocess.run(["sh", "-c", run.call_args.args[0][-1]], input=KEY, text=True, check=True)
                finally:
                    os.umask(old)
                self.assertEqual(path.read_text(), KEY)
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), mode)


class Guarded(http.server.BaseHTTPRequestHandler):
    """vLLM's rule: /v1 needs the Bearer key, /health does not."""

    def do_GET(self):
        self.server.seen.append((self.path, self.headers.get("Authorization")))
        if self.path.startswith("/away"):
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{self.server.server_address[1]}/v1/models")
            self.end_headers()
            return
        refused = self.path.startswith("/v1") and self.headers.get("Authorization") != f"Bearer {KEY}"
        self.send_response(401 if refused else 200)
        self.end_headers()
        self.wfile.write(b'{"data": [{"id": "m"}]}')

    def log_message(self, *_):
        pass


class ClientTest(unittest.TestCase):
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Guarded)
        self.server.seen = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(urllib.request.install_opener, None)

    def test_our_clients_send_the_key(self):
        with with_key(""):
            self.assertEqual(model_watch.failure(self.url, "m", 5), "HTTP 401")
        with with_key(KEY):
            self.assertIsNone(model_watch.failure(self.url, "m", 5))

    def test_the_watcher_still_runs_as_a_file(self):
        """docs/model-watch.md runs it so, isolated from the package."""
        result = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "spark_ds41f" / "model_watch.py"),
                                 "--url", "http://127.0.0.1:9", "--samples", "1"],
                                cwd="/", capture_output=True, text=True, timeout=60)
        self.assertEqual((result.returncode, result.stderr), (1, ""))
        self.assertIn('"status": "suspect"', result.stdout)

    def test_the_key_goes_to_this_site_only(self):
        with with_key(KEY), mock.patch.object(api_key, "site_hosts", return_value={"127.0.0.1", "dgx1"}):
            self.assertEqual(api_key.for_url(self.url), KEY)
            self.assertEqual(api_key.for_url("http://DGX1:8000/v1"), KEY)
            self.assertEqual(api_key.for_url("https://example.invalid/v1"), "")
            api_key.install()
            with self.assertRaises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(self.url + "/away", timeout=5)
            refused.exception.close()
        self.assertEqual(self.server.seen, [("/away", f"Bearer {KEY}"), ("/v1/models", None)])

    def test_a_request_keeps_its_own_authorization(self):
        with with_key(KEY):
            api_key.install()
            urllib.request.urlopen(urllib.request.Request(
                self.url + "/health", headers={"Authorization": "Bearer mine"}), timeout=5)
        self.assertEqual(self.server.seen, [("/health", "Bearer mine")])

    def test_without_a_key_nothing_is_installed(self):
        with with_key(""), mock.patch.object(urllib.request, "install_opener") as install:
            api_key.install()
            install.assert_not_called()
            self.assertIsNone(api_key.script_environment())

    def test_the_hosts_are_every_name_of_every_node(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory, "config")
            config.mkdir()
            (config / "nodes.json").write_text(json.dumps({"nodes": [
                {"name": "Spark-A", "management_ip": "192.0.2.1", "control_ip": "198.51.100.1"}]}))
            (config / "nodes-ring4.local.json").write_text(json.dumps({"nodes": [{"name": "spark-b"}]}))
            (config / "nodes-broken.local.json").write_text("{")
            with mock.patch.object(api_key, "ROOT", Path(directory)):
                self.assertEqual(api_key.site_hosts(), {"localhost", "127.0.0.1", "::1", "spark-a", "192.0.2.1",
                                                        "198.51.100.1", "spark-b"})

    def test_a_lab_script_starts_with_the_key_installed(self):
        with with_key(KEY):
            env = api_key.script_environment()
        self.assertNotIn(KEY, repr(env))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory, "out")
            with (with_key(KEY), mock.patch.object(lab, "ROOT", Path(directory)),
                  mock.patch.object(lab, "step_argv", return_value=["script.py"]),
                  mock.patch.object(lab.subprocess, "run",
                                    return_value=subprocess.CompletedProcess([], 0)) as run):
                self.assertEqual(lab.run_script({"out": str(out)}), 0)
            self.assertEqual(run.call_args.kwargs["env"][api_key.INSTALL_ENV], "1")


if __name__ == "__main__":
    unittest.main()

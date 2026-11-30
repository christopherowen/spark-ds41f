"""A first start on a new site: what the start says while it waits and when it refuses."""

import json
import subprocess
import unittest
from unittest import mock

import spark_ds41f as spark


def completed(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, stdout=stdout, stderr="")


class ExistingContainerTests(unittest.TestCase):
    def test_a_running_container_reads_as_serving_or_still_starting(self):
        inspection = json.dumps([{"State": {"Running": True, "StartedAt": "2026-11-29T10:00:00Z"}}])
        message = spark.existing_container_message("spark-ds41f", inspection)
        self.assertIn("already running (since 2026-11-29T10:00:00Z)", message)
        self.assertIn("still compiling kernels", message)
        self.assertIn("--replace", message)

    def test_a_stopped_container_reads_as_left_over(self):
        for inspection in (json.dumps([{"State": {"Running": False}}]), "not json"):
            message = spark.existing_container_message("spark-ds41f", inspection)
            self.assertIn("a stopped container spark-ds41f", message)
            self.assertIn("--replace", message)


class StartupProgressTests(unittest.TestCase):
    def test_the_line_names_the_time_and_the_heads_latest_log_line(self):
        head = {"name": "dgx1"}
        with mock.patch.object(spark, "run_ssh", return_value=completed("old\ncompiling kernel 12\n")) as ssh:
            line = spark.startup_progress({}, head, "spark-ds41f", 725)
        self.assertEqual(line, "still starting after 12m05s; dgx1: compiling kernel 12")
        self.assertEqual(ssh.call_args.args[2:], ("docker", "logs", "--tail", "1", "spark-ds41f"))

    def test_a_silent_container_still_reports(self):
        with mock.patch.object(spark, "run_ssh", return_value=completed("")):
            self.assertIn("no log line yet", spark.startup_progress({}, {"name": "dgx1"}, "c", 60))


class CheckoutMountTests(unittest.TestCase):
    def cluster(self, mounts: list[list[str]]) -> dict:
        return {
            "host": {"home": "/home/u"},
            "deployment": {"path": "{home}/projects/spark-ds41f"},
            "container": {"mounts": mounts},
        }

    def test_sync_creates_only_what_the_checkout_holds(self):
        cluster = self.cluster([
            ["{checkout}/cache", "/cache", "rw"],
            ["{home}/.cache/huggingface/hub", "/hub", "ro"],
            ["{home}/scratch", "/scratch", "rw"],
            ["{checkout}/../elsewhere", "/x", "rw"],
        ])
        checkout = spark.repository_path(cluster)
        self.assertEqual(spark.checkout_mount_sources(cluster, checkout), ["/home/u/projects/spark-ds41f/cache"])


class ModelSnapshotTests(unittest.TestCase):
    """The pinned snapshot is checked before a start, by name and size only."""

    def setUp(self):
        self.cluster = spark.read_cluster("config/cluster.json", "tp4-ring")
        self.cluster["host"]["home"] = "/home/u"
        self.nodes = {"ssh_user": "u", "nodes": [{"name": "dgx2", "rank": 1, "head": False}]}

    def problems(self, report: dict) -> list[str]:
        with mock.patch.object(spark, "run_ssh", return_value=completed(json.dumps(report))):
            return spark.node_model_problems(self.cluster, self.nodes, self.nodes["nodes"][0])

    def test_a_complete_snapshot_is_quiet(self):
        self.assertEqual(self.problems({"config": True, "shards": 128, "dangling": [], "absent": []}), [])

    def test_a_missing_snapshot_names_the_download(self):
        (problem,) = self.problems({"missing": "x"})
        self.assertIn("dgx2: the model snapshot is missing: /home/u/.cache/huggingface/hub/", problem)
        self.assertIn("hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --revision "
                      "1bae0e1088993b9b82de08f59de5be5a34e42170", problem)

    def test_an_interrupted_download_is_named(self):
        problems = self.problems({"config": True, "shards": 3, "dangling": ["a", "b", "c", "d", "e"],
                                  "absent": ["model-00004-of-00004.safetensors"]})
        self.assertEqual(len(problems), 2)
        self.assertIn("a, b, c and 2 more", problems[0])
        self.assertIn("model-00004-of-00004.safetensors", problems[1])
        (empty,) = self.problems({"config": True, "shards": 0, "dangling": [], "absent": []})
        self.assertIn("holds no weight files", empty)

    def test_the_node_script_reads_a_snapshot(self):
        import os, sys, tempfile
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "config.json"), "w") as handle:
                handle.write("{}")
            with open(os.path.join(root, "model.safetensors.index.json"), "w") as handle:
                json.dump({"weight_map": {"a": "m-1-of-2.safetensors", "b": "m-2-of-2.safetensors"}}, handle)
            with open(os.path.join(root, "m-1-of-2.safetensors"), "w") as handle:
                handle.write("x")
            os.symlink(os.path.join(root, "gone"), os.path.join(root, "m-2-of-2.safetensors"))
            out = subprocess.run([sys.executable, "-c", spark._NODE_MODEL_CHECK, root],
                                 text=True, stdout=subprocess.PIPE, check=True).stdout
            self.assertEqual(json.loads(out), {"config": True, "shards": 1,
                                               "dangling": ["m-2-of-2.safetensors"],
                                               "absent": ["m-2-of-2.safetensors"]})
            out = subprocess.run([sys.executable, "-c", spark._NODE_MODEL_CHECK, root + "/none"],
                                 text=True, stdout=subprocess.PIPE, check=True).stdout
            self.assertIn("missing", json.loads(out))


class KernelAgreementTests(unittest.TestCase):
    """A start needs every node on one kernel; which kernel is the profile's warning."""

    nodes = {"ssh_user": "u", "nodes": [{"name": f"dgx{rank + 1}", "rank": rank, "head": rank == 0}
                                        for rank in range(3)]}

    def problems(self, kernels: dict[str, str]) -> list[str]:
        def ssh(_nodes, node, *_command):
            answer = kernels.get(node["name"])
            return completed(answer, 0) if answer is not None else completed("", 255)
        with mock.patch.object(spark, "run_ssh", side_effect=ssh):
            return spark.kernel_agreement_problems(self.nodes)

    def test_one_kernel_everywhere_is_quiet_even_when_unqualified(self):
        newer = "7.0.0-1025-nvidia\n4096\n"
        self.assertEqual(self.problems({"dgx1": newer, "dgx2": newer, "dgx3": newer}), [])

    def test_nodes_that_differ_are_refused(self):
        (problem,) = self.problems({"dgx1": "7.0.0-1019-nvidia-64k\n65536\n",
                                    "dgx2": "7.0.0-1019-nvidia-64k\n65536\n",
                                    "dgx3": "7.0.0-1025-nvidia\n4096\n"})
        self.assertIn("the nodes run different kernels", problem)
        self.assertIn("dgx3 7.0.0-1025-nvidia with 4096-byte pages", problem)

    def test_an_unreadable_node_is_another_checks_to_report(self):
        same = "7.0.0-1019-nvidia\n4096\n"
        self.assertEqual(self.problems({"dgx1": same, "dgx2": same}), [])


if __name__ == "__main__":
    unittest.main()

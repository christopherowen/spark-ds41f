"""A first start on a new site: what the start says while it waits and when it refuses."""

import json
import subprocess
import sys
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

    def test_live_node_map_includes_head_mem_available(self):
        head = {"name": "dgx1"}
        nodes = {"nodes": [head]}
        with mock.patch.object(
            spark,
            "run_ssh",
            side_effect=[completed("packing NVMe expert slots\n"), completed("41.2 GiB")],
        ):
            line = spark.startup_progress(nodes, head, "spark-ds41f", 300)
        self.assertEqual(
            line,
            "still starting after 5m00s; dgx1 (MemAvailable 41.2 GiB): packing NVMe expert slots",
        )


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
        self.assertIn("hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision "
                      "8108c1f477ea07125394e8be834696f6f9b13cfe", problem)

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



class SiteSocketInterfaceTests(unittest.TestCase):
    """A socket interface the site names must be the one a node is started with."""

    names = ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "TP_SOCKET_IFNAME")

    def problems(self, site: str, mapped: str | None) -> list[str]:
        settings = {"environment": {name: site for name in self.names}}
        cluster = spark.cluster_recipe.with_site_settings(
            spark.read_cluster("config/cluster.json", "tp4-ring"), settings)
        nodes = spark.read_json("config/examples/nodes-ring4.json")
        for node in nodes["nodes"]:
            node.pop("management_interface", None)
            if mapped:
                node["management_interface"] = mapped
        return spark.site_environment_problems(cluster, nodes, settings)

    def test_a_site_value_is_rendered_where_the_node_map_names_none(self):
        self.assertEqual(self.problems("eno1", None), [])

    def test_a_site_value_that_agrees_with_the_node_map_is_quiet(self):
        self.assertEqual(self.problems("eno1", "eno1"), [])

    def test_a_site_value_the_node_map_replaces_is_refused_once(self):
        (problem,) = self.problems("lo", "enP7s7")
        self.assertIn("config/site.json sets GLOO_SOCKET_IFNAME=lo, NCCL_SOCKET_IFNAME=lo, TP_SOCKET_IFNAME=lo",
                      problem)
        self.assertIn("dgx1, dgx2, dgx3, dgx4 would start with enP7s7", problem)
        self.assertIn("management_interface enP7s7", problem)
        self.assertIn("Change management_interface in the node map", problem)

    def test_a_site_that_names_no_interface_asks_nothing(self):
        cluster = spark.read_cluster("config/cluster.json", "tp4-ring")
        with mock.patch.object(spark.topology, "node_environment", side_effect=AssertionError("rendered")):
            self.assertEqual(spark.site_environment_problems(cluster, {"nodes": [{"name": "dgx1"}]}, {}), [])

    def test_ced_replay_window_in_site_settings_is_not_treated_as_socket_interface(self):
        settings = {"environment": {"VLLM_DS41_CED_REPLAY_WINDOW": "256"}}
        cluster = spark.cluster_recipe.with_site_settings(
            spark.read_cluster("config/cluster.json", "tp4-ring"), settings
        )
        nodes = spark.read_json("config/examples/nodes-ring4.json")
        cluster["distributed"]["master_addr"] = nodes["nodes"][0]["management_ip"]
        upstreams = spark.read_json("upstreams.lock.json")
        self.assertEqual(spark.site_environment_problems(cluster, nodes, settings), [])
        with mock.patch.object(spark.cluster_recipe, "site_settings", return_value=settings):
            problems = spark.local_doctor(cluster, nodes, upstreams)
        self.assertEqual(problems, [])
        bad = dict(cluster, environment=dict(cluster["environment"], VLLM_DS41_CED_REPLAY_WINDOW="64"))
        with mock.patch.object(spark.cluster_recipe, "site_settings", return_value={}):
            bad_problems = spark.local_doctor(bad, nodes, upstreams)
        self.assertTrue(any("VLLM_DS41_CED_REPLAY_WINDOW" in str(p) for p in bad_problems))


class SteeredEngineTests(unittest.TestCase):
    """A steering file that goes missing under an engine that loaded it is one warning."""

    nodes = {"ssh_user": "u", "nodes": [{"name": f"dgx{rank + 1}", "rank": rank, "head": rank == 0}
                                        for rank in range(3)]}
    cluster = {"container": {"name": "spark-ds41f"}}

    def steered(self, answers: dict[str, str | None]) -> bool:
        def ssh(_nodes, node, *command):
            self.assertEqual(command[:3], ("docker", "inspect", "--format"))
            answer = answers.get(node["name"])
            return completed(answer, 0) if answer is not None else completed("", 1)
        with mock.patch.object(spark, "run_ssh", side_effect=ssh):
            return spark.engine_steered(self.cluster, self.nodes)

    def test_every_running_rank_started_with_the_vector(self):
        steered = 'true ["PATH=/usr/bin","WEIGHTLESS_STEER_PATH=/glp/vector.gguf"]\n'
        self.assertTrue(self.steered({"dgx1": steered, "dgx2": steered, "dgx3": steered}))

    def test_ranks_that_differ_are_left_to_the_drift_checks(self):
        steered = 'true ["WEIGHTLESS_STEER_PATH=/glp/vector.gguf"]\n'
        self.assertFalse(self.steered({"dgx1": steered, "dgx2": 'true ["PATH=/usr/bin"]\n', "dgx3": steered}))

    def test_no_running_engine_is_not_a_steered_one(self):
        stopped = 'false ["WEIGHTLESS_STEER_PATH=/glp/vector.gguf"]\n'
        self.assertFalse(self.steered({}))
        self.assertFalse(self.steered({"dgx1": stopped, "dgx2": "true not-json\n"}))

    def test_the_warning_says_the_engine_is_sound_and_what_the_next_start_serves(self):
        cluster = spark.read_cluster("releases/spark-ds41f-1209/cluster.json", "tp4-ring")
        warning = spark.steered_without_file(cluster, "/home/u/hub/vector.gguf", ["dgx3"])
        self.assertIsInstance(warning, spark.Warn)
        self.assertIn("no longer on dgx3 (/home/u/hub/vector.gguf)", warning)
        self.assertIn("deepseek-v4.1-flash-weightless is still served beside deepseek-v4.1-flash", warning)
        self.assertIn("The next start would serve deepseek-v4.1-flash only", warning)
        self.assertIn("hf download msuiche/", warning)


class LiveNoteTests(unittest.TestCase):
    """`doctor --live` says what it read on a fleet that conforms."""

    profile = {"release": "7.0.0-1019-nvidia-64k", "page_size": 65536}

    def test_the_qualified_kernel_on_every_node(self):
        kernels = {f"dgx{n}": ("7.0.0-1019-nvidia-64k", 65536) for n in (1, 2, 3, 4)}
        self.assertEqual(spark.uniform_kernel_line(kernels, self.profile),
                         "kernel: 7.0.0-1019-nvidia-64k, 65536-byte pages on all 4 nodes (the qualified kernel)")

    def test_another_kernel_on_every_node_is_named_as_unqualified(self):
        kernels = {f"dgx{n}": ("7.0.0-1025-nvidia-64k", 65536) for n in (1, 2, 3)}
        line = spark.uniform_kernel_line(kernels, self.profile)
        self.assertIn("on all 3 nodes (not qualified here; the profile's is 7.0.0-1019-nvidia-64k)", line)

    def test_nodes_that_differ_are_listed(self):
        kernels = {"dgx1": ("7.0.0-1019-nvidia-64k", 65536), "dgx2": ("7.0.0-1025-nvidia", 4096)}
        self.assertEqual(spark.uniform_kernel_line(kernels, self.profile),
                         "kernel: 7.0.0-1019-nvidia-64k, 65536-byte pages on dgx1; "
                         "7.0.0-1025-nvidia, 4096-byte pages on dgx2")

    def test_the_steering_file_line(self):
        profile = {"glp": {"file": "vector.gguf"}}
        self.assertIsNone(spark.glp_line({}, [], [], 3))
        self.assertEqual(spark.glp_line(profile, [], ["dgx1", "dgx2", "dgx3"], 3),
                         "GLP: vector.gguf with the pinned sha256 on all 3 nodes")
        self.assertEqual(spark.glp_line(profile, [], ["dgx1"], 3),
                         "GLP: vector.gguf with the pinned sha256 on dgx1")
        # A missing file is the warning's to report, once.
        self.assertIsNone(spark.glp_line(profile, ["dgx2"], ["dgx1"], 3))

    def test_the_lora_adapter_line(self):
        pinned = {
            "lora": {
                "served_model_name": "deepseek-v4.1-flash-ultra",
                "repo": "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2",
                "revision": "51d564197d509291d07c404eba56d9143664ee7b",
                "sha256": "7ba2fd567fc7762c1901c3928c497668542931a5713c1f4b2b6ed0a77693b1a1",
            }
        }
        self.assertIsNone(spark.lora_line({}, [], [], 3))
        self.assertEqual(
            spark.lora_line(pinned, [], ["dgx1", "dgx2", "dgx3"], 3),
            "LoRA: JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2@51d564197d50 "
            "(deepseek-v4.1-flash-ultra) with the pinned sha256 on all 3 nodes",
        )
        self.assertIsNone(spark.lora_line(pinned, ["dgx2"], ["dgx1"], 3))


class MissingVectorLiveTests(unittest.TestCase):
    """`doctor --live` with the steering file gone from one node, against a whole profile."""

    quiet = ("site_node_problems", "desktop_problems", "boot_order_problems", "modeset_problems",
             "fbdev_problems", "drm_card_problems", "drm_master_problems", "console_mode_problems",
             "splash_problems", "idle_service_warnings", "nvme_coalescing_warnings", "nvme_apst_warnings",
             "wireless_warnings", "lldpd_warnings", "fan_control_problems", "roce_gid_findings",
             "node_model_problems", "clock_latch_problems",
             "memory_block_warnings", "running_image_problems", "cpuset_problems")

    def setUp(self):
        self.profile = spark.read_cluster("releases/spark-ds41f-1209/cluster.json", "tp4-ring")
        self.profile["host"]["home"] = "/home/u"
        self.nodes = spark.read_json("config/examples/nodes-ring4.json")
        self.stock = spark.cluster_recipe.without_glp(self.profile)

    def live(self, started_from: dict, missing: set[str]) -> tuple[list[str], list[str]]:
        def ssh(_nodes, node, *command, timeout=None):
            if command[:2] == ("test", "-e"):
                return completed("", 1 if node["name"] in missing else 0)
            if command[:3] == ("docker", "inspect", "--format"):
                env = [f"{key}={value}" for key, value in spark.expected_environment(started_from, node).items()]
                return completed("true " + json.dumps(env))
            if command[:2] == ("docker", "inspect"):
                return completed(json.dumps([{
                    "Image": "sha256:" + "1" * 64, "State": {"Running": True},
                    "Config": {"Image": started_from["container"]["image"],
                               "Cmd": spark.expected_command(started_from, node),
                               "Env": [f"{key}={value}"
                                       for key, value in spark.expected_environment(started_from, node).items()]},
                    "HostConfig": {"Binds": spark.expected_binds(started_from), "CpusetCpus": ""},
                }]))
            return completed("")

        facts = "kernel=7.0.0-1019-nvidia-64k\npage_kb=64\n"
        notes: list[str] = []
        with mock.patch.multiple(spark, **{name: mock.Mock(return_value=[]) for name in self.quiet}), \
                mock.patch.object(spark, "kernel_policy_path", return_value=spark.ROOT / "absent.json"), \
                mock.patch.object(spark, "roce_gid_setting", return_value=(None, [])), \
                mock.patch.object(spark, "remote_shell", return_value=completed(facts)), \
                mock.patch.object(spark, "read_running_image", return_value={"Config": {"Env": []}}), \
                mock.patch.object(spark, "run_ssh", side_effect=ssh):
            return spark.live_doctor(self.profile, self.nodes, notes), notes

    def test_an_engine_that_loaded_the_vector_is_one_warning_not_a_drift_storm(self):
        (finding,), notes = self.live(self.profile, {"dgx3"})
        self.assertIsInstance(finding, spark.Warn)
        self.assertIn("GLP steering file is no longer on dgx3", finding)
        self.assertIn("nothing is wrong with the engine", finding)
        self.assertEqual(notes[0], "kernel: 7.0.0-1019-nvidia-64k, 65536-byte pages on all 4 nodes "
                                   "(the qualified kernel)")
        self.assertEqual(len(notes), 1)

    def test_an_engine_started_without_the_vector_is_one_warning_too(self):
        (finding,), notes = self.live(self.stock, {"dgx3"})
        self.assertIsInstance(finding, spark.Warn)
        self.assertIn("GLP steering file is not installed on dgx3", finding)
        self.assertEqual([note.split(":")[0] for note in notes], ["kernel"])

    def test_a_steered_engine_whose_file_is_gone_would_drift_against_the_stock_profile(self):
        # What the same state reported before: the comparison this fix replaces.
        with mock.patch.object(spark, "engine_steered", return_value=False):
            findings, _ = self.live(self.profile, {"dgx3"})
        errors, warnings = spark.split_findings(findings)
        self.assertEqual(len(warnings), 1)
        self.assertEqual(len(errors), 24)


class MissingLoraLiveTests(unittest.TestCase):
    """`doctor --live` with the LoRA adapter directory absent on one node."""

    quiet = (
        *MissingVectorLiveTests.quiet,
        "node_glp_problems",
    )

    def setUp(self):
        self.profile = spark.read_cluster("experiments/2026-12-20-ultra-model-selector/tp4.json")
        self.profile["host"]["home"] = "/home/u"
        self.nodes = spark.read_json("config/examples/nodes-ring4.json")
        self.without_lora = spark.cluster_recipe.without_lora(self.profile)

    def live(self, started_from: dict, missing: set[str]) -> tuple[list[str], list[str]]:
        def ssh(_nodes, node, *command, timeout=None):
            if command[:2] == ("test", "-e"):
                return completed("", 0)
            if command[:2] == ("test", "-d"):
                return completed("", 1 if node["name"] in missing else 0)
            if command[:3] == ("docker", "inspect", "--format"):
                env = [f"{key}={value}" for key, value in spark.expected_environment(started_from, node).items()]
                return completed("true " + json.dumps(env))
            if command[:2] == ("docker", "inspect"):
                return completed(json.dumps([{
                    "Image": "sha256:" + "1" * 64, "State": {"Running": True},
                    "Config": {"Image": started_from["container"]["image"],
                               "Cmd": spark.expected_command(started_from, node),
                               "Env": [f"{key}={value}"
                                       for key, value in spark.expected_environment(started_from, node).items()]},
                    "HostConfig": {"Binds": spark.expected_binds(started_from), "CpusetCpus": ""},
                }]))
            return completed("")

        facts = "kernel=7.0.0-1019-nvidia-64k\npage_kb=64\n"
        notes: list[str] = []
        with mock.patch.multiple(spark, **{name: mock.Mock(return_value=[]) for name in self.quiet}), \
                mock.patch.object(spark, "kernel_policy_path", return_value=spark.ROOT / "absent.json"), \
                mock.patch.object(spark, "roce_gid_setting", return_value=(None, [])), \
                mock.patch.object(spark, "remote_shell", return_value=completed(facts)), \
                mock.patch.object(spark, "read_running_image", return_value={"Config": {"Env": []}}), \
                mock.patch.object(spark, "run_ssh", side_effect=ssh):
            return spark.live_doctor(self.profile, self.nodes, notes), notes

    def test_an_engine_started_without_lora_is_one_warning_and_zero_errors(self):
        (finding,), notes = self.live(self.without_lora, {"dgx3"})
        self.assertIsInstance(finding, spark.Warn)
        self.assertIn("LoRA adapter directory is not installed on dgx3", finding)
        self.assertIn("serves deepseek-v4.1-flash, deepseek-v4.1-flash-weightless, deepseek-v4.1-flash-lite only", finding)
        self.assertIn("bin/spark doctor --download", finding)
        self.assertEqual([note.split(":")[0] for note in notes], ["kernel", "GLP"])

    def test_an_engine_that_loaded_lora_before_dir_went_missing_is_one_warning(self):
        (finding,), notes = self.live(self.profile, {"dgx3"})
        self.assertIsInstance(finding, spark.Warn)
        self.assertIn("LoRA adapter directory is no longer on dgx3", finding)
        self.assertIn("nothing is wrong with the engine", finding)
        self.assertEqual([note.split(":")[0] for note in notes], ["kernel", "GLP"])


class OutputOrderTests(unittest.TestCase):
    def test_a_redirected_plan_is_written_before_its_refusal(self):
        # stdout to a pipe or file is block-buffered unless the command line-buffers it,
        # which would put a refusal on stderr ahead of the plan it refers to.
        code = ("import sys, spark_ds41f as s\n"
                "before = sys.stdout.line_buffering\n"
                "s.main(['site', 'shape'])\n"
                "print(before, sys.stdout.line_buffering)\n")
        out = subprocess.run([sys.executable, "-c", code], cwd=spark.ROOT, text=True,
                             stdout=subprocess.PIPE, check=True).stdout
        self.assertEqual(out.splitlines()[-1], "False True")


if __name__ == "__main__":
    unittest.main()

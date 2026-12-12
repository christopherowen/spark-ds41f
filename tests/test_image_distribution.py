"""Content identity and fail-closed image inspection, without Docker or SSH."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spark_ds41f as spark


class ImageDistributionTest(unittest.TestCase):
    def setUp(self):
        self.cluster = {"container": {"image": "candidate", "expected_labels": {"source.tree": "wanted"}}}
        self.nodes = {"ssh_user": "user", "nodes": [
            {"name": "head", "head": True, "management_ip": "head"},
            {"name": "worker", "head": False, "management_ip": "worker"},
        ]}
        self.image = {"Id": "sha256:" + "1" * 64,
                      "RootFS": {"Layers": ["sha256:" + "a" * 64]},
                      "Config": {"Labels": {"source.tree": "wanted"}, "Env": ["MODE=good"]}}
        self.held = {node["name"]: copy.deepcopy(self.image) for node in self.nodes["nodes"]}
        self.held["worker"]["Id"] = "sha256:" + "2" * 64
        self.failures = {}
        self.inspections = []

    def inspect(self, _nodes, node, *command):
        self.assertEqual(command[:3], ("docker", "image", "inspect"))
        self.assertEqual(len(command), 4)
        self.inspections.append((node["name"], command[3]))
        return self.failures.get(node["name"], subprocess.CompletedProcess(
            command, 0, json.dumps([self.held[node["name"]]]), ""))

    def local(self, image=None):
        return mock.patch.object(spark.subprocess, "run", return_value=subprocess.CompletedProcess(
            [], 0, json.dumps([image or self.image]), ""))

    def copies(self):
        with self.local(), mock.patch.object(spark, "run_ssh", side_effect=self.inspect):
            return spark.image_copies(self.cluster, self.nodes, "config/candidate.json")

    def test_different_store_ids_with_identical_content_need_no_copy(self):
        identity, problem, differ = self.copies()
        self.assertIsNone(problem)
        self.assertEqual(identity, spark.image_content_identity(self.image))
        self.assertEqual(differ, [])

    def test_equal_layers_with_different_source_labels_or_environment_need_repair(self):
        for field, changed in (("Labels", {"source.tree": "stale"}), ("Env", ["MODE=bad"])):
            with self.subTest(field=field):
                self.held["worker"] = copy.deepcopy(self.image)
                self.held["worker"]["Config"][field] = changed
                self.assertEqual([n["name"] for n in self.copies()[2]], ["worker"])

    def test_explicit_missing_image_is_repairable(self):
        self.failures["worker"] = subprocess.CompletedProcess([], 1, "", "Error: No such image: candidate")
        self.assertEqual([n["name"] for n in self.copies()[2]], ["worker"])

    def test_failed_or_malformed_remote_inspection_prevents_any_distribution(self):
        bad = [subprocess.CompletedProcess([], 255, "", "SSH timed out"),
               subprocess.CompletedProcess([], 1, "", "permission denied: docker.sock")]
        bad += [subprocess.CompletedProcess([], 0, output, "") for output in (
            "not-json", "[]", "{}", "[{}, {}]", "[null]",
            json.dumps([{"RootFS": {"Layers": []}, "Config": {}}]),
            json.dumps([{**self.image, "Config": {"Labels": "invalid"}}]),
        )]
        args = argparse.Namespace(apply=True, cluster_config="config/candidate.json", tag=None)
        for failure in bad:
            with self.subTest(output=failure.stdout, error=failure.stderr):
                self.failures["worker"] = failure
                with self.local(), mock.patch.object(spark, "configuration", return_value=(self.cluster, self.nodes, {})), \
                        mock.patch.object(spark, "cluster_config_path", return_value=(None, args.cluster_config)), \
                        mock.patch.object(spark, "run_ssh", side_effect=self.inspect), \
                        mock.patch.object(spark, "load_image") as load, self.assertRaises(SystemExit):
                    spark.command_build_distribute(args)
                load.assert_not_called()

    def test_malformed_or_failed_local_inspection_is_not_a_missing_build_warning(self):
        for result in (subprocess.CompletedProcess([], 0, "[]", ""),
                       subprocess.CompletedProcess([], 0, "broken", ""),
                       subprocess.CompletedProcess([], 1, "", "Cannot connect to Docker daemon")):
            with self.subTest(result=result), mock.patch.object(spark.subprocess, "run", return_value=result), \
                    self.assertRaises(SystemExit):
                spark.local_image(self.cluster, "candidate", "config/candidate.json")

    def test_explicit_other_tag_keeps_label_exemption_but_requires_its_complete_content(self):
        other = copy.deepcopy(self.image)
        other["Config"]["Labels"] = {"source.tree": "another-source"}
        self.held = {node["name"]: copy.deepcopy(other) for node in self.nodes["nodes"]}
        self.held["worker"]["Config"]["Env"] = ["MODE=stale"]
        with self.local(other), mock.patch.object(spark, "run_ssh", side_effect=self.inspect):
            identity, problem, differ = spark.image_copies(self.cluster, self.nodes, "config/candidate.json", "other")
        self.assertIsNone(problem)
        self.assertEqual(identity, spark.image_content_identity(other))
        self.assertEqual([n["name"] for n in differ], ["worker"])
        self.assertEqual(set(self.inspections), {("head", "other"), ("worker", "other")})

    def test_a_successful_load_still_requires_the_full_expected_content(self):
        wanted = spark.image_content_identity(self.image)
        for changed in (False, True):
            with self.subTest(changed=changed):
                self.held["worker"]["Config"]["Env"] = ["MODE=bad"] if changed else ["MODE=good"]
                with mock.patch.object(spark.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "loaded", "")), \
                        mock.patch.object(spark, "run_ssh", side_effect=self.inspect):
                    failure = spark.load_image(self.nodes, self.nodes["nodes"][1], "candidate", wanted)
                if changed:
                    self.assertIn("image content", failure)
                else:
                    self.assertIsNone(failure)

    def test_failed_load_does_not_claim_verification(self):
        with mock.patch.object(spark.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "load failed")), \
                mock.patch.object(spark, "run_ssh") as inspect:
            failure = spark.load_image(self.nodes, self.nodes["nodes"][1], "candidate", spark.image_content_identity(self.image))
        self.assertIn("load failed", failure)
        inspect.assert_not_called()


class RingTransferTest(unittest.TestCase):
    def setUp(self):
        self.nodes = {"ssh_user": "user", "nodes": [
            {"name": f"n{i}", "rank": i, "head": i == 0,
             "roce_peer_hcas": {str((i + d) % 4): ["port"] for d in (-1, 1)}}
            for i in range(4)
        ]}
        self.head, self.dest, self.direct, self.builder = self.nodes["nodes"]
        self.dest["transfer_host"] = "n1-internal"
        self.builder["transfer_host"] = "n3-internal"
        host = mock.patch.object(spark, "local_host_aliases", return_value={"n3"})
        self.aliases = host.start()
        self.addCleanup(host.stop)

    def test_only_the_opposite_link_uses_a_relay_and_the_head_goes_first(self):
        missing = [self.dest, self.head, self.direct]
        self.assertEqual(spark.image_transfer_order(self.nodes, missing),
                         [self.head, self.dest, self.direct])
        self.assertIn("n0, n1 via n0, n2", spark.image_plan("img", None, missing, self.nodes))
        self.assertIsNone(spark.image_relay(self.nodes, self.builder))
        self.assertIsNone(spark.image_relay(self.nodes, self.direct))
        for aliases in ({"n0"}, {"n2"}, {"external"}):
            self.aliases.return_value = aliases
            self.assertIsNone(spark.image_relay(self.nodes, self.dest))

    def test_direct_and_switched_copies_do_not_require_the_head(self):
        del self.dest["transfer_host"]
        self.assertIsNone(spark.image_relay(self.nodes, self.dest))
        self.dest["transfer_host"] = "n1-internal"
        del self.builder["roce_peer_hcas"]
        self.assertIsNone(spark.image_relay(self.nodes, self.dest))

    def test_relay_must_have_the_verified_content(self):
        for stale in (None, {"content": "other"}):
            with mock.patch.object(spark, "image_identity", return_value=stale), \
                    mock.patch.object(spark, "run_ssh") as send:
                failure = spark.load_image(self.nodes, self.dest, "img", {"content": "wanted"})
            self.assertIn("head image content", failure)
            send.assert_not_called()

    def test_transfer_executes_on_the_head_and_checks_the_destination(self):
        expected = {"content": "wanted"}
        for after in (expected, {"content": "different"}):
            with mock.patch.object(spark, "image_identity", side_effect=[expected, after]) as check, \
                    mock.patch.object(spark, "run_ssh", return_value=subprocess.CompletedProcess(
                        [], 0, "loaded", "")) as send:
                failure = spark.load_image(self.nodes, self.dest, "img", expected)
            self.assertEqual(failure is None, after == expected)
            self.assertEqual(check.call_args_list, [mock.call(self.nodes, n, "img")
                                                    for n in (self.head, self.dest)])
            args = send.call_args.args
            self.assertEqual(args[:6], (self.nodes, self.head, "bash", "-o", "pipefail", "-c"))
            self.assertIn("docker save img | ssh", args[6])
            self.assertIn("user@n1-internal docker load", args[6])

    def test_relay_failure_names_both_ends_and_does_not_retry_over_management(self):
        result = subprocess.CompletedProcess([], 255, "", "Could not resolve hostname")
        with mock.patch.object(spark, "image_identity", return_value={}) as check, \
                mock.patch.object(spark, "run_ssh", return_value=result) as send:
            error = spark.load_image(self.nodes, self.dest, "img", {})
        self.assertIn("n1: failed to load img via n0", error)
        self.assertIn("transfer_host from n0", error)
        self.assertEqual(send.call_count, 1)
        check.assert_called_once_with(self.nodes, self.head, "img")


if __name__ == "__main__":
    unittest.main()

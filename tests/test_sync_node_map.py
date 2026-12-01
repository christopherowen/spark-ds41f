"""A node map from NVIDIA Sync's cluster details passes the recipe's own node-map checks."""

import sys
import unittest
from pathlib import Path

import spark_ds41f as spark

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import sync_node_map  # noqa: E402

FIXTURES = ROOT / "tests/fixtures"


def converted(name: str, count: int, **options) -> dict:
    details = sync_node_map.parse_details((FIXTURES / name).read_text(encoding="utf-8"))
    management = {f"Spark-{index}": f"192.0.2.{70 + index}" for index in range(1, count + 1)}
    return sync_node_map.node_map(details, management, "ubuntu", **options)


def problems(shape: str, nodes: dict) -> list[str]:
    """The recipe's node-map checks, with the head's address taken from the map as the
    configuration loader takes it."""
    cluster = spark.read_cluster("config/cluster.json", shape)
    cluster["distributed"]["master_addr"] = next(
        node["management_ip"] for node in nodes["nodes"] if node["head"])
    return spark.topology.problems(cluster, nodes)


class SyncNodeMapTests(unittest.TestCase):
    def test_a_triangle_serves_the_triangle_shapes(self):
        nodes = converted("sync-cluster-details-ring3.yaml", 3)
        self.assertEqual([node["name"] for node in nodes["nodes"]], ["Spark-1", "Spark-2", "Spark-3"])
        self.assertEqual(nodes["nodes"][0]["roce_peer_hcas"],
                         {"1": ["rocep1s0f0", "roceP2p1s0f0"], "2": ["rocep1s0f1", "roceP2p1s0f1"]})
        self.assertEqual(nodes["nodes"][1]["roce_subnets"]["rocep1s0f1"], "10.200.72.0/24")
        for shape in ("tp3-triangle", "tp3-triangle-4k"):
            self.assertEqual(problems(shape, nodes), [])

    def test_a_ring_is_ranked_round_its_cables(self):
        nodes = converted("sync-cluster-details-ring4.yaml", 4)
        self.assertEqual([node["name"] for node in nodes["nodes"]], ["Spark-1", "Spark-3", "Spark-2", "Spark-4"])
        self.assertEqual([node["rank"] for node in nodes["nodes"]], [0, 1, 2, 3])
        self.assertEqual(sorted(nodes["nodes"][0]["roce_peer_hcas"]), ["1", "3"])
        self.assertEqual(problems("tp4-ring", nodes), [])

    def test_another_head_is_rank_zero(self):
        nodes = converted("sync-cluster-details-ring3.yaml", 3, head="Spark-2")
        self.assertEqual([(node["name"], node["head"]) for node in nodes["nodes"]],
                         [("Spark-2", True), ("Spark-1", False), ("Spark-3", False)])
        self.assertEqual(problems("tp3-triangle", nodes), [])

    def test_a_device_is_named_by_its_hostname(self):
        hostnames = {"Spark-1": "spark-a1b2", "Spark-2": "spark-c3d4", "Spark-3": "spark-e5f6"}
        nodes = converted("sync-cluster-details-ring3.yaml", 3, hostnames=hostnames)
        self.assertEqual([node["name"] for node in nodes["nodes"]], ["spark-a1b2", "spark-c3d4", "spark-e5f6"])
        # Only the names change: the cabling is what the aliases gave.
        aliased = converted("sync-cluster-details-ring3.yaml", 3)
        for named, alias in zip(nodes["nodes"], aliased["nodes"]):
            self.assertEqual({**named, "name": alias["name"]}, alias)
        self.assertEqual(problems("tp3-triangle", nodes), [])

    def test_a_ring_keeps_its_ranks_under_hostnames(self):
        hostnames = {f"Spark-{index}": f"spark-000{index}" for index in (1, 2, 3, 4)}
        nodes = converted("sync-cluster-details-ring4.yaml", 4, hostnames=hostnames)
        self.assertEqual([node["name"] for node in nodes["nodes"]],
                         ["spark-0001", "spark-0003", "spark-0002", "spark-0004"])
        self.assertEqual(problems("tp4-ring", nodes), [])

    def test_the_head_is_named_by_alias_or_hostname(self):
        hostnames = {"Spark-2": "spark-c3d4"}
        for head in ("Spark-2", "spark-c3d4"):
            nodes = converted("sync-cluster-details-ring3.yaml", 3, head=head, hostnames=hostnames)
            self.assertEqual([(node["name"], node["head"]) for node in nodes["nodes"]],
                             [("spark-c3d4", True), ("Spark-1", False), ("Spark-3", False)])

    def test_a_hostname_for_no_device_and_a_repeated_name_are_refused(self):
        with self.assertRaises(SystemExit) as refused:
            converted("sync-cluster-details-ring3.yaml", 3, hostnames={"Spark-9": "spark-a1b2"})
        self.assertIn("--hostname names Spark-9, which the file does not list", str(refused.exception))
        with self.assertRaises(SystemExit) as refused:
            converted("sync-cluster-details-ring3.yaml", 3, hostnames={"Spark-1": "Spark-2"})
        self.assertIn("every node needs its own name", str(refused.exception))

    def test_the_command_writes_hostnames_and_says_which_aliases_it_kept(self):
        import contextlib
        import io
        import json
        arguments = [str(FIXTURES / "sync-cluster-details-ring3.yaml"),
                     *(option for index in (1, 2, 3)
                       for option in ("--management-ip", f"Spark-{index}=192.0.2.{70 + index}")),
                     "--ssh-user", "ubuntu"]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(sync_node_map.main([*arguments, "--hostname", "Spark-1=spark-a1b2"]), 0)
        self.assertEqual([node["name"] for node in json.loads(out.getvalue())["nodes"]],
                         ["spark-a1b2", "Spark-2", "Spark-3"])
        self.assertIn("note: Spark-2, Spark-3 keep Sync's alias as a name", err.getvalue())
        self.assertIn("--hostname ALIAS=NAME", err.getvalue())
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            sync_node_map.main([*arguments, *(option for index, name in enumerate(("a", "b", "c"), 1)
                                              for option in ("--hostname", f"Spark-{index}=spark-{name}"))])
        self.assertEqual(err.getvalue(), "")

    def test_what_sync_does_not_record_is_asked_for(self):
        details = sync_node_map.parse_details(
            (FIXTURES / "sync-cluster-details-ring3.yaml").read_text(encoding="utf-8"))
        with self.assertRaises(SystemExit) as refused:
            sync_node_map.node_map(details, {"Spark-1": "192.0.2.71"}, "ubuntu")
        self.assertIn("--management-ip Spark-2=<ip> --management-ip Spark-3=<ip>", str(refused.exception))

    def test_a_subnet_with_one_end_is_refused(self):
        details = sync_node_map.parse_details(
            (FIXTURES / "sync-cluster-details-ring3.yaml").read_text(encoding="utf-8"))
        details["devices"][2]["interfaces"][0]["ip"] = "10.200.99.2/24"
        with self.assertRaises(SystemExit) as refused:
            converted_map = sync_node_map.node_map(
                details, {f"Spark-{index}": f"192.0.2.{70 + index}" for index in (1, 2, 3)}, "ubuntu")
            self.fail(converted_map)
        self.assertIn("does not join exactly two devices", str(refused.exception))


if __name__ == "__main__":
    unittest.main()

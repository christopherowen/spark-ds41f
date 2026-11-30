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

"""Topology mistakes must fail before contacting a node or opening a QP."""

import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import spark_ds41f as spark
topology = spark.topology


# A configuration recorded before sparknet, without fabric.transport: r5p's
# TP3 configuration, which ran RoCEnante's direct-peer collectives.
PRE_SPARKNET_BASE = "experiments/2026-10-05-tilelang-r6/r5p/cluster-64k.json"


class TopologyTest(unittest.TestCase):
    def setUp(self):
        # The recipe's triangle (sparknet's oneshot-direct) is the base the tooling generates from.
        self.base = spark.read_cluster("config/cluster.json", "tp3-triangle")
        # This fixture is a triangle even on a host configured for another shape.
        self.three = spark.read_json("config/nodes.example.json")
        head = next(node for node in self.three["nodes"] if node.get("head"))
        self.base["distributed"]["master_addr"] = head["management_ip"]
        self.four = spark.read_json("config/examples/nodes-ring4.json")
        self.ring = topology.candidate(self.base, self.four, "config/examples/nodes-ring4.json")

    def test_promoted_environment_and_commands_are_unchanged(self):
        self.assertEqual(topology.problems(self.base, self.three), [])
        for node in self.three["nodes"]:
            expected = {k: str(v) for k, v in self.base["environment"].items()}
            hcas = sorted({hca for route in node["roce_peer_hcas"].values() for hca in route})
            expected.update(VLLM_HOST_IP=node["management_ip"], NCCL_IB_HCA="=" + ",".join(hcas),
                            SPARKNET_ROCE_PEER_HCAS=json.dumps(node["roce_peer_hcas"], separators=(",", ":")),
                            SPARKNET_ROCE_TOPOLOGY="direct")
            if topology.gid_pinned(self.base):
                if "roce_gid_index" in node:
                    expected.update(NCCL_IB_GID_INDEX=str(node["roce_gid_index"]),
                                    SPARKNET_ROCE_GID_INDEX=str(node["roce_gid_index"]))
            elif "roce_subnets" in node:
                expected["SPARKNET_ROCE_SUBNETS"] = json.dumps(
                    dict(sorted(node["roce_subnets"].items())), separators=(",", ":")
                )
            self.assertEqual(topology.node_environment(self.base, node), expected)
            command = spark.expected_command(self.base, node)
            started, promoted = command[:len(self.base["serve_args"])], list(self.base["serve_args"])
            # Which boots may read each other's KV from disk is added at the start.
            at = promoted.index("--kv-transfer-config") + 1
            transfer = json.loads(started[at])
            for name in ("nvme_identity_paths", "nvme_profile_digest"):
                self.assertTrue(transfer["kv_connector_extra_config"].pop(name))
            self.assertEqual(transfer, json.loads(promoted[at]))
            started[at] = promoted[at]
            self.assertEqual(started, promoted)

    def test_four_node_candidate_has_consistent_target_and_draft_sizes(self):
        original = copy.deepcopy(self.base)
        self.assertEqual(topology.problems(self.ring, self.four), [])
        for flag in ("--tensor-parallel-size", "--nnodes"):
            self.assertEqual(topology.argument(self.ring, flag), "4")
        self.assertEqual(json.loads(topology.argument(self.ring, "--speculative-config"))["draft_tensor_parallel_size"], 4)
        self.assertEqual(self.ring["container"], self.base["container"])
        self.assertEqual(self.base, original)
        self.assertFalse(self.ring["deployment"]["launch_enabled"])
        self.assertNotIn("branch", self.ring["deployment"])

    def test_fourth_node_is_rendered_headless_with_oneshot_ring4_settings(self):
        node = self.four["nodes"][3]
        command = spark.rendered_docker_command(self.ring, node)
        self.assertIn("--headless", command)
        self.assertEqual(command[command.index("--node-rank") + 1], "3")
        env = spark.expected_environment(self.ring, node)
        self.assertEqual(env["SPARKNET_ROCE_TOPOLOGY"], "ring4")
        self.assertEqual(set(json.loads(env["SPARKNET_ROCE_PEER_HCAS"])), {"2", "0"})

    def test_cli_accepts_a_fourth_node_and_validates_against_selected_map(self):
        args = spark.parser().parse_args(["--cluster-config", "ring4.json", "render", "dgx4"])
        self.assertEqual(args.node, "dgx4")
        with mock.patch.object(spark, "configuration", return_value=(self.ring, self.four, {})), mock.patch("builtins.print") as output:
            self.assertEqual(args.func(args), 0)
            self.assertIn("--node-rank 3", str(output.call_args))
        with self.assertRaises(SystemExit):
            spark.node_by_name(self.three, "dgx4")

    def test_three_node_candidate_stays_on_existing_fast_path(self):
        candidate = topology.candidate(self.base, self.three, "config/nodes.json")
        self.assertEqual(topology.problems(candidate, self.three), [])
        self.assertEqual(candidate["environment"], self.base["environment"])
        self.assertEqual(candidate["serve_args"], self.base["serve_args"])

    def test_four_nodes_cannot_use_direct_peer_transport(self):
        self.ring["fabric"]["transport"] = "oneshot-direct"
        self.assertTrue(any("four nodes without a switch use nccl-ring, oneshot-ring4" in p for p in topology.problems(self.ring, self.four)))

    def test_retired_and_missing_transports_are_refused(self):
        # RoCEnante's and plain-NCCL transports are retired; a configuration recorded
        # without a transport ran rocenante-direct.
        for mode in ("rocenante-direct", "rocenante-ring4", "rocenante-mesh4",
                     "nccl-ring", "nccl-switched", "nccl-socket"):
            changed = copy.deepcopy(self.base)
            changed["fabric"]["transport"] = mode
            self.assertIn(f"unknown fabric transport {mode!r}", topology.problems(changed, self.three))
        recorded = spark.read_json(PRE_SPARKNET_BASE)
        recorded["distributed"]["master_addr"] = self.base["distributed"]["master_addr"]
        self.assertIsNone(topology.transport(recorded))
        self.assertTrue(any("fabric.transport is required" in p for p in topology.problems(recorded, self.three)))

    def test_ring_policy_rejects_each_unsafe_override(self):
        keys = {**topology.fabric(self.ring).render.RING_ENV, "VLLM_ENABLE_PCIE_ALLREDUCE": "0"}
        for key in keys:
            with self.subTest(key=key):
                candidate = copy.deepcopy(self.ring)
                candidate["environment"][key] = "invalid"
                self.assertTrue(any(key in p for p in topology.problems(candidate, self.four)))

    def test_stale_three_node_argument_and_draft_config_rejected(self):
        for flag in ("--tensor-parallel-size", "--nnodes"):
            candidate = copy.deepcopy(self.ring)
            topology.set_argument(candidate, flag, "3")
            self.assertTrue(any(flag in p for p in topology.problems(candidate, self.four)))
        topology.set_argument(self.ring, "--speculative-config", '{"draft_tensor_parallel_size":3}')
        self.assertTrue(any("draft_tensor" in p for p in topology.problems(self.ring, self.four)))

    def test_qualified_ring_channels_preserve_neighbor_constraints(self):
        for channels in ("1", "2", "4", "8"):
            candidate = copy.deepcopy(self.ring)
            for key in ("NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS"):
                candidate["environment"][key] = channels
            self.assertEqual(topology.problems(candidate, self.four), [])
            env = topology.node_environment(candidate, self.four["nodes"][0])
            self.assertEqual(env["NCCL_MAX_NCHANNELS"], channels)
            candidate["environment"]["NCCL_ALGO"] = "Tree"
            self.assertTrue(any("NCCL_ALGO" in p for p in topology.problems(candidate, self.four)))
        for lower, upper in (("1", "4"), ("3", "3"), ("0", "0"), ("16", "16")):
            candidate = copy.deepcopy(self.ring)
            candidate["environment"].update(NCCL_MIN_NCHANNELS=lower, NCCL_MAX_NCHANNELS=upper)
            self.assertTrue(any("NCCL_MIN_NCHANNELS" in p for p in topology.problems(candidate, self.four)))

    def test_ep_and_multiple_parallel_groups_rejected(self):
        self.ring["serve_args"].append("--enable-expert-parallel")
        topology.set_argument(self.ring, "--pipeline-parallel-size", "2")
        errors = topology.problems(self.ring, self.four)
        self.assertTrue(any("all-to-all" in p for p in errors))
        self.assertTrue(any("pipeline" in p for p in errors))

    def test_ring_requires_neighbours_in_rank_order(self):
        node = self.four["nodes"][0]
        node["roce_peer_hcas"]["2"] = node["roce_peer_hcas"].pop("3")
        self.assertTrue(any("cable/rank order" in p for p in topology.problems(self.ring, self.four)))

    def test_ring_rejects_reused_interface_and_asymmetric_stripes(self):
        node = self.four["nodes"][0]
        node["roce_peer_hcas"]["1"] = ["rocep1s0f1"]
        errors = topology.problems(self.ring, self.four)
        self.assertTrue(any("distinct local HCAs" in p for p in errors))
        self.assertTrue(any("reciprocal" in p for p in errors))

    def test_ring_rejects_missing_or_shared_cable_subnets(self):
        self.four["nodes"][0]["roce_subnets"].pop("rocep1s0f0")
        errors = topology.problems(self.ring, self.four)
        self.assertTrue(any("roce_subnets" in p for p in errors))
        self.assertTrue(any("exactly the two" in p for p in errors))

    def test_duplicate_ranks_and_missing_head_rejected(self):
        self.four["nodes"][3]["rank"] = 2
        self.assertTrue(any("contiguous" in p for p in topology.problems(self.ring, self.four)))
        self.three["nodes"][0]["head"] = False
        self.assertTrue(any("exactly one head node" in p for p in topology.problems(self.base, self.three)))

    def test_live_gids_by_address_and_a_pinned_slot(self):
        node = self.four["nodes"][0]

        def gid(address):  # as sysfs prints it, which roce_gid_query passes on
            raw = "".join(f"{int(octet):02x}" for octet in address.split("."))
            return f"0000:0000:0000:0000:0000:ffff:{raw[:4]}:{raw[4:]}"
        lines = [f"{hca} 4 RoCEv2 {gid(subnet.replace('.0/24', '.1'))} en0" for hca, subnet in node["roce_subnets"].items()]
        output = "\n".join(lines)
        # By address: one IPv4 RoCE v2 GID in each cable's subnet, at any index.
        self.assertEqual(topology.gid_subnet_problems(node, output), [])
        self.assertEqual(topology.gid_subnet_problems(node, output.replace(" 4 RoCEv2", " 5 RoCEv2")), [])
        [wrong] = topology.gid_subnet_problems(node, output.replace(gid("10.40.0.1"), gid("10.40.2.1")))
        self.assertIn("dgx1: rocep1s0f0 has no IPv4 RoCE v2 GID in its cable subnet 10.40.0.0/24 (it has 10.40.2.1 "
                      "at index 4)", wrong)
        [two] = topology.gid_subnet_problems(node, output + "\nrocep1s0f0 6 RoCEv2 ::ffff:10.40.0.9 en0")
        self.assertIn("rocep1s0f0 has 2 IPv4 RoCE v2 GIDs in 10.40.0.0/24 (indices 4, 6)", two)
        [extra] = topology.gid_subnet_problems(node, output + "\nrocep1s0f0 2 RoCEv2 ::ffff:192.0.2.1 en0")
        self.assertIn("also has an IPv4 RoCE v2 GID outside 10.40.0.0/24 (192.0.2.1 at index 2); NCCL takes", extra)
        self.assertEqual(topology.gid_subnet_problems(node, "rocep1s0f0 missing\n" + "\n".join(lines[1:])), [])
        # By default the promoted ring finds GIDs by subnet address; a configuration
        # that pins a slot (here NCCL's, moved per node) must also find the GID there.
        self.assertFalse(topology.gid_pinned(self.ring))
        pinned = copy.deepcopy(self.ring)
        pinned["environment"]["SPARKNET_ROCE_GID_INDEX"] = "3"
        node["roce_gid_index"] = 4
        self.assertTrue(topology.gid_pinned(pinned))
        self.assertEqual(spark.roce_gid_pins(pinned, node), {4: ["SPARKNET_ROCE_GID_INDEX"]})
        self.assertEqual(spark.roce_gid_findings(pinned, node, output), [])
        moved = spark.roce_gid_findings(pinned, node, output.replace(" 4 RoCEv2", " 5 RoCEv2"))
        self.assertEqual(len(moved), len(node["roce_subnets"]))
        self.assertIn("dgx1: rocep1s0f0 GID index 4 (fixed by SPARKNET_ROCE_GID_INDEX) is empty; its IPv4 RoCE v2 GID is "
                      "at index 5; re-activate en0 with nmcli while nothing uses RDMA", moved)
        missing = spark.roce_gid_findings(pinned, node, "rocep1s0f0 missing\n" + "\n".join(lines[1:]))
        self.assertEqual(missing, ["dgx1: RDMA device rocep1s0f0 is missing"])

    def test_probe_is_bounded_and_does_not_share_serving_ipc(self):
        command = spark.collective_probe_command(self.ring, self.four, self.four["nodes"][3], 29999)
        self.assertIn("600s", command)
        self.assertIn("--memory=12g", command)
        self.assertNotIn("--ipc=host", command)
        self.assertIn("--entrypoint=/usr/bin/timeout", command)
        self.assertEqual(command[command.index("--world-size") + 1], "4")

    def test_nodes_path_round_trip_and_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nodes.json").write_text(json.dumps(self.four))
            candidate = copy.deepcopy(self.ring)
            candidate["nodes_config"] = "nodes.json"
            candidate.pop("upstreams_config", None)  # the temporary root holds its own lock
            (root / "cluster.json").write_text(json.dumps(candidate))
            (root / "upstreams.lock.json").write_text("{}")
            with mock.patch.object(spark, "ROOT", root):
                _, nodes, _ = spark.configuration(argparse.Namespace(cluster_config="cluster.json"))
                self.assertEqual(nodes, self.four)
                for path in ("../escape.json", "/tmp/escape.json"):
                    with self.assertRaises(SystemExit):
                        spark.repository_config_path(path)

    def test_ring4_stripe_order_must_match_the_remote_cable(self):
        cluster, _ = self.sparknet()
        self.four["nodes"][0]["roce_peer_hcas"]["1"].reverse()
        self.assertTrue(any("same stripe position" in p for p in topology.problems(cluster, self.four)))
        self.assertTrue(any("same stripe position" in p for p in topology.problems(self.ring, self.four)))

    def test_ring4_candidate_generates_oneshot_ring4(self):
        cluster, _ = self.sparknet()
        generated = topology.candidate(cluster, self.four, "config/examples/nodes-ring4.json")
        self.assertEqual(topology.problems(generated, self.four), [])
        self.assertEqual(generated["container"], cluster["container"])
        self.assertEqual(topology.transport(generated), "oneshot-ring4")
        self.assertEqual(generated["environment"].get("VLLM_DISABLE_PYNCCL"), "1")

    def sparknet(self):
        """The sparknet candidate on the example ring map, with its lock."""
        experiment = "experiments/2026-10-04-tilelang-1m"
        cluster = spark.read_json(f"{experiment}/candidate.json")
        cluster["distributed"]["master_addr"] = next(n for n in self.four["nodes"] if n.get("head"))["management_ip"]
        lock = spark.read_json(f"{experiment}/upstreams.lock.json")
        active = set(spark.BUILD_PROJECTS) | set(spark.LISTED_BUILD_PROJECTS)
        lock["sources"] = {
            name: source
            for name, source in lock["sources"].items()
            if name in active or source.get("kind") != "git"
        }
        return cluster, lock

    def test_oneshot_ring4_runs_sparknet_under_its_own_names(self):
        cluster, lock = self.sparknet()
        self.assertEqual(topology.transport(cluster), "oneshot-ring4")
        self.assertEqual(topology.problems(cluster, self.four), [])
        self.assertEqual([p for p in spark.local_doctor(cluster, self.four, lock) if not isinstance(p, spark.Warn)], [])
        for node in self.four["nodes"]:
            env = spark.expected_environment(cluster, node)
            self.assertEqual(env["SPARKNET_ROCE_TOPOLOGY"], "ring4")
            self.assertEqual(set(json.loads(env["SPARKNET_ROCE_PEER_HCAS"])),
                             {str((node["rank"] - 1) % 4), str((node["rank"] + 1) % 4)})
            # A sparknet before 0.5.0 reads one slot: this configuration pins it.
            self.assertEqual(env["SPARKNET_ROCE_GID_INDEX"], str(node.get("roce_gid_index", 3)))
            self.assertNotIn("SPARKNET_ROCE_SUBNETS", env)
            self.assertNotIn("--disable-custom-all-reduce", spark.expected_command(cluster, node))
        self.assertEqual(spark.roce_gid_pins(cluster, self.four["nodes"][1]),
                         {3: ["SPARKNET_ROCE_GID_INDEX", "NCCL_IB_GID_INDEX"]})

    def test_sparknet_by_address_renders_subnets_and_pins_nothing(self):
        cluster, lock = self.sparknet()
        for key in ("NCCL_IB_GID_INDEX", "SPARKNET_ROCE_GID_INDEX"):
            del cluster["environment"][key]
        self.assertFalse(topology.gid_pinned(cluster))
        self.assertEqual(topology.problems(cluster, self.four), [])
        for node in self.four["nodes"]:
            env = spark.expected_environment(cluster, node)
            self.assertFalse([k for k in env if "GID_INDEX" in k])
            self.assertEqual(json.loads(env["SPARKNET_ROCE_SUBNETS"]), node["roce_subnets"])
            self.assertEqual(spark.roce_gid_pins(cluster, node), {})
        # The slot of a node is no longer configuration.
        self.four["nodes"][2]["roce_gid_index"] = 5
        [refused] = topology.problems(cluster, self.four)
        self.assertIn("dgx3: roce_gid_index is not read by a configuration that finds GIDs by address", refused)
        del self.four["nodes"][2]["roce_gid_index"]
        # A sparknet that reads a slot cannot run unpinned: it would take slot 3 whatever the table holds.
        errors = [p for p in spark.local_doctor(cluster, self.four, lock) if not isinstance(p, spark.Warn)]
        self.assertEqual(errors, ["a configuration that pins no GID slot needs sparknet 0.5.0 or later, which finds "
                                  "each HCA's GID by address; the lock's sparknet is 0.2.0"])
        lock["sources"]["sparknet"]["version"] = "0.5.0"
        self.assertEqual([p for p in spark.local_doctor(cluster, self.four, lock) if not isinstance(p, spark.Warn)], [])

    def test_oneshot_refuses_mismatched_settings_and_images(self):
        cluster, lock = self.sparknet()
        changed = copy.deepcopy(cluster)
        changed["environment"]["SPARKNET_ROCE_TOPOLOGY"] = "direct"
        self.assertTrue(any("SPARKNET_ROCE_TOPOLOGY" in p for p in topology.problems(changed, self.four)))
        changed = copy.deepcopy(cluster)
        changed["serve_args"].append("--disable-custom-all-reduce")
        self.assertTrue(any("custom all-reduce enabled" in p for p in topology.problems(changed, self.four)))
        local_only = copy.deepcopy(self.base)
        local_only["fabric"] = {"transport": "local"}
        local_only["environment"]["SPARKNET_ROCE_SPIN_LIMIT"] = "1"
        self.assertTrue(any("does not run sparknet" in p for p in topology.problems(local_only, {"nodes": [self.three["nodes"][0]]})))
        # oneshot-* needs an image with sparknet's collectives.
        older = spark.read_json("experiments/2026-10-04-streamed-embeddings/upstreams.lock.json")
        self.assertTrue(any("requires an image with" in str(p) for p in spark.local_doctor(cluster, self.four, older)))

    def test_create_never_overwrites_an_existing_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nodes.json").write_text(json.dumps(self.four))
            (root / "candidate.json").write_text("preserve me")
            with mock.patch.object(spark, "ROOT", root), mock.patch.object(spark, "configuration", return_value=(self.base, self.three, {})):
                with self.assertRaises(FileExistsError):
                    spark.command_topology_create(argparse.Namespace(nodes_config="nodes.json", output="candidate.json"))
            self.assertEqual((root / "candidate.json").read_text(), "preserve me")

    def test_former_repository_url_names_the_renamed_repository(self):
        current = "https://github.com/christopherowen/spark-ds41f.git"
        self.assertEqual(self.base["deployment"]["repository"], current)
        for former in ("https://github.com/christopherowen/spark3-vllm-ds41f",
                       "https://github.com/christopherowen/spark3-vllm-ds41f.git/"):
            self.assertEqual(spark.normalized_repository_url(former),
                             spark.normalized_repository_url(current))
        self.assertNotEqual(spark.normalized_repository_url("https://github.com/example/spark-ds41f"),
                            spark.normalized_repository_url(current))

    def test_control_ip_overrides_vllm_host_ip_and_master_addr(self):
        nodes = copy.deepcopy(self.four)
        for idx, node in enumerate(nodes["nodes"], 1):
            node["control_ip"] = f"192.168.100.{idx}"
        cand = topology.candidate(self.base, nodes, "config/nodes-ring.json")
        self.assertEqual(cand["distributed"]["master_addr"], "192.168.100.1")
        self.assertEqual(topology.problems(cand, nodes), [])
        env = topology.node_environment(cand, nodes["nodes"][1])
        self.assertEqual(env["VLLM_HOST_IP"], "192.168.100.2")


    def test_two_node_switched_and_direct_topologies_are_valid(self):
        switched = spark.read_cluster("config/cluster.json", "tp3-switched")
        two_switched = spark.read_json("config/examples/nodes-switched.json")
        two_switched["nodes"] = [copy.deepcopy(n) for n in two_switched["nodes"][:2]]
        switched["distributed"]["master_addr"] = two_switched["nodes"][0]["management_ip"]
        two_switched_cand = topology.candidate(switched, two_switched, "config/nodes.json")
        self.assertEqual(topology.problems(two_switched_cand, two_switched), [])

        two_direct = copy.deepcopy(self.four)
        two_direct["nodes"] = [copy.deepcopy(n) for n in two_direct["nodes"][:2]]
        for n in two_direct["nodes"]:
            other = "1" if n["rank"] == 0 else "0"
            kept_hcas = list(n["roce_peer_hcas"][other])
            n["roce_peer_hcas"] = {other: kept_hcas}
            n["roce_subnets"] = {h: n["roce_subnets"][h] for h in kept_hcas}
        direct_base = copy.deepcopy(self.base)
        direct_base["distributed"]["master_addr"] = two_direct["nodes"][0]["management_ip"]
        two_direct_cand = topology.candidate(direct_base, two_direct, "config/nodes.json")
        self.assertEqual(topology.problems(two_direct_cand, two_direct), [])

    def test_tp3_chain_always_places_middle_node_as_control_head_and_renders(self):
        chain_example = spark.read_json("config/examples/nodes-chain3.json")
        derived = topology.chain3_node_map(self.four)
        self.assertEqual(derived, chain_example)
        self.assertEqual([n["name"] for n in derived["nodes"]], ["dgx2", "dgx1", "dgx3"])
        self.assertEqual([n["rank"] for n in derived["nodes"]], [0, 1, 2])
        self.assertEqual([n["head"] for n in derived["nodes"]], [True, False, False])

        rotated = topology.chain3_node_map(self.four, keep=(1, 2, 3))
        self.assertEqual([n["name"] for n in rotated["nodes"]], ["dgx3", "dgx2", "dgx4"])
        self.assertEqual([n["rank"] for n in rotated["nodes"]], [0, 1, 2])
        self.assertEqual([n["head"] for n in rotated["nodes"]], [True, False, False])

        dgx1_middle = topology.chain3_node_map(self.four, keep=(3, 0, 1))
        self.assertEqual([n["name"] for n in dgx1_middle["nodes"]], ["dgx1", "dgx4", "dgx2"])
        self.assertEqual([n["rank"] for n in dgx1_middle["nodes"]], [0, 1, 2])
        self.assertEqual([n["head"] for n in dgx1_middle["nodes"]], [True, False, False])

        with self.assertRaises(ValueError):
            topology.chain3_node_map(self.four, keep=(0, 2, 3))

        cluster = spark.read_cluster("experiments/2026-12-27-candidate-91/tp3-chain.json")
        cluster["distributed"]["master_addr"] = chain_example["nodes"][0]["management_ip"]
        self.assertEqual(topology.transport(cluster), "oneshot-chain3")
        self.assertEqual(spark.doctor._cluster_shape(cluster), "tp3-chain")
        self.assertNotIn("NCCL_SWITCHLESS_BIDIRECTIONAL", cluster["environment"])
        self.assertEqual(topology.problems(cluster, chain_example), [])

        for node in chain_example["nodes"]:
            env = topology.node_environment(cluster, node)
            self.assertEqual(env["SPARKNET_ROCE_TOPOLOGY"], "chain3")
            self.assertEqual([k for k in env if k.startswith(("NCCL_", "TORCH_NCCL_"))], [])
            peer_hcas = json.loads(env["SPARKNET_ROCE_PEER_HCAS"])
            expected_peers = {"1", "2"} if node["rank"] == 0 else {"0"}
            self.assertEqual(set(peer_hcas), expected_peers)
            expected_hca_count = 4 if node["rank"] == 0 else 2
            self.assertEqual(sum(len(hcas) for hcas in peer_hcas.values()), expected_hca_count)

        cand_base = copy.deepcopy(self.base)
        cand_base["upstreams_config"] = cluster["upstreams_config"]
        cand = topology.candidate(cand_base, chain_example, "config/examples/nodes-chain3.json")
        self.assertEqual(topology.transport(cand), "oneshot-chain3")
        self.assertEqual(topology.problems(cand, chain_example), [])

        # Putting an end node at rank 0 (head=true) must be refused on oneshot-chain3.
        end_head = {
            **chain_example,
            "nodes": [
                {
                    "name": "dgx1",
                    "rank": 0,
                    "management_ip": "192.0.2.1",
                    "head": True,
                    "roce_peer_hcas": {"1": ["rocep1s0f0", "roceP2p1s0f0"]},
                    "roce_subnets": {"rocep1s0f0": "10.40.0.0/24", "roceP2p1s0f0": "10.41.0.0/24"},
                },
                {
                    "name": "dgx2",
                    "rank": 1,
                    "management_ip": "192.0.2.2",
                    "head": False,
                    "roce_peer_hcas": {
                        "0": ["rocep1s0f1", "roceP2p1s0f1"],
                        "2": ["rocep1s0f0", "roceP2p1s0f0"],
                    },
                    "roce_subnets": {
                        "rocep1s0f0": "10.40.1.0/24",
                        "roceP2p1s0f0": "10.41.1.0/24",
                        "rocep1s0f1": "10.40.0.0/24",
                        "roceP2p1s0f1": "10.41.0.0/24",
                    },
                },
                {
                    "name": "dgx3",
                    "rank": 2,
                    "management_ip": "192.0.2.3",
                    "head": False,
                    "roce_peer_hcas": {"1": ["rocep1s0f1", "roceP2p1s0f1"]},
                    "roce_subnets": {"rocep1s0f1": "10.40.1.0/24", "roceP2p1s0f1": "10.41.1.0/24"},
                },
            ],
        }
        end_head_cluster = copy.deepcopy(cluster)
        end_head_cluster["distributed"]["master_addr"] = "192.0.2.1"
        end_head_problems = topology.problems(end_head_cluster, end_head)
        self.assertTrue(any("middle node" in p for p in end_head_problems), end_head_problems)

        bad_edge = copy.deepcopy(chain_example)
        bad_edge["nodes"][1]["roce_peer_hcas"]["2"] = ["rocep1s0f1", "roceP2p1s0f1"]
        self.assertTrue(any("roce_peer_hcas must name peers" in p
                            for p in topology.problems(cluster, bad_edge)))

        bad_stripe = copy.deepcopy(chain_example)
        bad_stripe["nodes"][1]["roce_peer_hcas"]["0"].reverse()
        self.assertTrue(any("same stripe position" in p for p in topology.problems(cluster, bad_stripe)))

        bad_env = copy.deepcopy(cluster)
        bad_env["environment"]["NCCL_SWITCHLESS_BIDIRECTIONAL"] = "1"
        self.assertTrue(any("NCCL_SWITCHLESS_BIDIRECTIONAL" in p for p in topology.problems(bad_env, chain_example)))

        bad_disabled = copy.deepcopy(cluster)
        bad_disabled["serve_args"].append("--disable-custom-all-reduce")
        self.assertTrue(any("custom all-reduce enabled" in p for p in topology.problems(bad_disabled, chain_example)))

        bad_pynccl = copy.deepcopy(cluster)
        bad_pynccl["environment"]["VLLM_DISABLE_PYNCCL"] = "0"
        self.assertTrue(any("VLLM_DISABLE_PYNCCL=1" in p
                            for p in topology.problems(bad_pynccl, chain_example)))

    def test_candidate_91_tp1_64k_and_tp1_4k_profiles_resolve_distinct_shapes_and_slots(self):
        tp1_64k = spark.read_cluster("experiments/2026-12-27-candidate-91/tp1.json")
        tp1_4k = spark.read_cluster("experiments/2026-12-27-candidate-91/tp1-4k.json")
        tp1_4k_dev = spark.read_cluster("experiments/2026-12-27-candidate-91/tp1-4k-dev.json")
        ac_64k = json.loads(topology.argument(tp1_64k, "--additional-config"))
        ac_4k = json.loads(topology.argument(tp1_4k, "--additional-config"))

        self.assertEqual(spark.doctor._cluster_shape(tp1_64k), "tp1")
        self.assertEqual(tp1_64k["host"]["kernel"]["page_size"], 65536)
        self.assertTrue(tp1_64k["host"]["kernel"]["memory_saver_required"])
        self.assertTrue(tp1_64k["host"]["display_carveout_weights"])
        self.assertTrue(ac_64k["display_carveout_weights"])
        self.assertEqual(ac_64k["expert_offload"]["global_slots"], 5927)
        self.assertEqual(ac_64k["memguard_gib"], tp1_64k["host"]["memguard_gib"])

        self.assertEqual(spark.doctor._cluster_shape(tp1_4k), "tp1-4k")
        self.assertEqual(tp1_4k["host"]["kernel"]["release"], "7.0.0-1027-nvidia")
        self.assertEqual(tp1_4k["host"]["kernel"]["page_size"], 4096)
        self.assertFalse(tp1_4k["host"]["kernel"]["memory_saver_required"])
        self.assertFalse(tp1_4k["host"]["display_carveout_weights"])
        self.assertFalse(ac_4k["display_carveout_weights"])
        self.assertEqual(ac_4k["expert_offload"]["global_slots"], 5472)

        self.assertEqual(spark.doctor._cluster_shape(tp1_4k_dev), "tp1-4k")
        self.assertEqual(tp1_4k_dev["environment"].get("VLLM_SERVER_DEV_MODE"), "1")
        self.assertEqual(json.loads(topology.argument(tp1_4k_dev, "--additional-config"))["expert_offload"]["global_slots"], 5472)

if __name__ == "__main__":
    unittest.main()

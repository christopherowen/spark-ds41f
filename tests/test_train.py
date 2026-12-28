"""bin/spark train: the trainer's pin, turning chats into examples, sessions, and serving an adapter."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import spark_ds41f as spark  # noqa: E402
from spark_ds41f import lab, sonar, train  # noqa: E402

_spec = importlib.util.spec_from_file_location("train_tokenize", ROOT / "scripts" / "train_tokenize.py")
train_tokenize = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_tokenize)

RING = json.loads((ROOT / "config/examples/nodes-ring4.json").read_text())
TRIANGLE = json.loads((ROOT / "config/nodes.example.json").read_text())


def ring_profile() -> dict:
    return spark.read_cluster("config/cluster.json", "tp4-ring")


class Folder(unittest.TestCase):
    """A throwaway repository root for everything the commands write."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def make_run(self, **changes) -> dict:
        folder = self.root / train.RUNS / "demo"
        folder.mkdir(parents=True)
        for name in ("train.jsonl", "held-out.jsonl"):
            (folder / name).write_text(json.dumps({"ids": [1, 2, 3], "loss_weights": [0, 1, 1]}) + "\n")
        source = train.pin()
        run = {
            "schema": train.RUN_SCHEMA, "name": "demo", "created": "2026-12-22T00:00:00Z", "shape": "tp4-ring",
            "base_model": train.base_model(ring_profile()),
            "trainer": {"revision": source["revision"], "tree": source["patched_tree"]},
            "max_example_tokens": 4096, "examples": {"train": 9, "held_out": 1, "left_out": 0},
            "files": {n: train.file_sha256(folder / n) for n in ("train.jsonl", "held-out.jsonl")},
            "settings": dict(train.DEFAULTS), **changes}
        (folder / "run.json").write_text(json.dumps(run))
        return run


class PinTest(unittest.TestCase):
    def test_the_pin_is_whole(self):
        source = train.pin()
        self.assertEqual(train.pin_problems(source), [])
        self.assertEqual(source["revision_url"],
                         f"https://github.com/exploitintel/dsv41-train/commit/{source['revision']}")
        self.assertIn("Copyright (c) 2026 Exploit Intel", (train.patches(source)[0].parent / "LICENSE").read_text())

    def test_not_in_the_release_lock(self):
        self.assertNotIn("dsv41-train", (ROOT / "upstreams.lock.json").read_text())

    def test_every_shape_it_names_exists(self):
        shapes = json.loads((ROOT / "config/cluster.json").read_text())["shapes"]
        self.assertLessEqual(set(train.pin()["shapes"]), set(shapes))

    def test_a_limit_needs_evidence(self):
        source = train.pin()
        source["shapes"]["tp4-ring"]["max_example_tokens"] = 32768
        self.assertEqual(train.pin_problems(source), ["shapes.tp4-ring names no evidence for its max_example_tokens"])

    def test_a_memory_option_the_trainer_lacks(self):
        source = train.pin()
        source["shapes"]["tp3-triangle"]["memory_options"]["moe-chunk"] = 1
        self.assertEqual(train.pin_problems(source), ["shapes.tp3-triangle.memory_options: unknown moe-chunk"])

    def test_a_missing_patch_series(self):
        problems = train.pin_problems({**train.pin(), "patch_series": "patches/dsv41-train/none"})
        self.assertEqual(problems, ["missing patch patches/dsv41-train/none"])


class LimitTest(unittest.TestCase):
    def setUp(self):
        self.source = {"shapes": {"open": {"max_example_tokens": None}, "passed": {"max_example_tokens": 1000}}}

    def limit(self, *arguments):
        return train.example_limit(self.source, *arguments)

    def test_a_shape_without_gates_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "not qualified on open"):
            self.limit("open", 500, False)
        with self.assertRaisesRegex(SystemExit, "needs --max-example-tokens"):
            self.limit("open", None, True)
        self.assertEqual(self.limit("open", 500, True), 500)

    def test_a_measured_limit_holds(self):
        self.assertEqual(self.limit("passed", None, False), 1000)
        self.assertEqual(self.limit("passed", 200, False), 200)
        with self.assertRaisesRegex(SystemExit, "up to 1,000 tokens"):
            self.limit("passed", 1001, True)

    def test_other_shapes(self):
        with self.assertRaisesRegex(SystemExit, "does not run on tp5-switched"):
            self.limit("tp5-switched", None, True)
        with self.assertRaisesRegex(SystemExit, "name the recipe"):
            self.limit(None, None, True)


class CheckoutTest(Folder):
    """The pinned commit with a patch series, from a local repository in place of the pin's URL."""

    URL = "https://example.invalid/trainer.git"

    def setUp(self):
        super().setUp()
        upstream = self.root / "upstream"
        upstream.mkdir()
        self.upstream = upstream

        def git(*args):
            return subprocess.run(["git", *args], cwd=upstream, check=True, capture_output=True, text=True).stdout
        commit = ("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-a", "-m", "x")
        (upstream / "a.py").write_text("one\n")
        git("init", "-q")
        git("add", "-A")
        git(*commit)
        revision = git("rev-parse", "HEAD").strip()
        (upstream / "a.py").write_text("two\n")
        series = self.root / "patches" / "series"
        series.parent.mkdir()
        (series.parent / "0001.patch").write_text(git("diff"))
        series.write_text("# comment\n0001.patch\n")
        git(*commit)
        git("config", "uploadpack.allowReachableSHA1InWant", "true")
        self.source = {"upstream": self.URL, "revision": revision, "patch_series": "patches/series",
                       "patched_tree": git("rev-parse", "HEAD^{tree}").strip()}

    def fetch(self, **changes):
        real = sonar._git

        def git(*args, cwd=None):
            return real(*(str(self.upstream) if a == self.URL else a for a in args), cwd=cwd)
        with mock.patch.object(train, "ROOT", self.root), mock.patch.object(sonar, "_git", git):
            return train.checkout({**self.source, **changes})

    def test_fetched_patched_and_found_again(self):
        path = self.fetch()
        self.assertEqual((path / "a.py").read_text(), "two\n")
        self.assertEqual(self.fetch(), path)
        self.assertEqual([p.name for p in path.parent.iterdir()], [path.name])  # no staging left

    def test_an_edited_checkout_is_refused(self):
        (self.fetch() / "a.py").write_text("three\n")
        with self.assertRaisesRegex(SystemExit, "is not the pinned trainer"):
            self.fetch()

    def test_a_series_that_gives_another_tree_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "is not patched_tree"):
            self.fetch(patched_tree="0" * 40)
        self.assertEqual(list((self.root / train.CHECKOUTS).iterdir()), [])


class TokenizeTest(unittest.TestCase):
    """The weights, with a small template that behaves as the server's does: a thinking prompt opens
    the reasoning, and the reasoning of a reply before the last user message is left out."""

    USER, REPLY, OPEN, CLOSE, END = 1, 2, 3, 4, 5

    def render(self, messages, tools, add_generation_prompt, thinking=False, **options):
        last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        ids = []
        for index, message in enumerate(messages):
            if message["role"] == "user":
                ids += [self.USER, *map(ord, message["content"])]
                continue
            ids.append(self.REPLY)
            thought = train_tokenize.reasoning(message) if index > last_user else ""
            ids += [self.OPEN, *map(ord, thought)] if thinking and index > last_user else []
            ids += [self.CLOSE, *map(ord, message["content"]), self.END]
        if add_generation_prompt:
            ids += [self.REPLY, self.OPEN if thinking else self.CLOSE]
        return ids

    def learned(self, row):
        ids, weights, untrained = train_tokenize.encode_row(row, self.render)
        self.assertEqual(len(ids), len(weights))
        return "".join(chr(i) for i, w in zip(ids, weights) if w and i > 9), untrained

    def test_every_plain_reply_is_learned_and_nothing_else(self):
        row = {"messages": [{"role": "user", "content": "ab"}, {"role": "assistant", "content": "CD"},
                            {"role": "user", "content": "ef"}, {"role": "assistant", "content": "GH"}]}
        self.assertEqual(self.learned(row), ("CDGH", 0))

    def test_an_earlier_reply_whose_reasoning_the_server_drops_is_context(self):
        row = {"messages": [{"role": "user", "content": "ab"},
                            {"role": "assistant", "reasoning_content": "xx", "content": "CD"},
                            {"role": "user", "content": "ef"},
                            {"role": "assistant", "reasoning_content": "yy", "content": "GH"}]}
        self.assertEqual(self.learned(row), ("yyGH", 1))

    def test_a_reply_that_does_not_continue_its_prompt(self):
        with self.assertRaisesRegex(ValueError, "no reply to learn"):
            train_tokenize.encode_row({"messages": [{"role": "assistant", "content": "a"}]},
                                      lambda messages, tools, prompt, **options: [9] if prompt else [1, 2])

    def test_rows_it_cannot_use(self):
        reply = {"role": "assistant", "content": "a"}
        for row, why in (({}, "needs a messages list"), ({"messages": [reply], "text": "x"}, "unknown keys: text"),
                         ({"messages": [reply, {"role": "user", "content": "b"}]}, "does not end with an assistant"),
                         ({"messages": [{"role": "robot"}]}, "role is not one of"),
                         ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}, reply]}, "other than text")):
            self.assertIn(why, train_tokenize.problem_of(row))
        self.assertIsNone(train_tokenize.problem_of({"messages": [reply], "tools": []}))


class SplitTest(unittest.TestCase):
    ROWS = [{"line": n, "ids": [n] * (n + 1), "weights": [1] * (n + 1)} for n in range(1, 21)]

    def test_the_same_examples_are_held_out_whatever_their_order(self):
        train_rows, held, long = train.split_examples(self.ROWS, 0.2, 100, False)
        self.assertEqual((len(train_rows), len(held), long), (16, 4, []))
        again = train.split_examples([{**r, "line": 50 - r["line"]} for r in reversed(self.ROWS)], 0.2, 100, False)
        self.assertCountEqual([r["ids"] for r in again[1]], [r["ids"] for r in held])

    def test_long_examples_are_refused_unless_dropped(self):
        with self.assertRaisesRegex(SystemExit, r"2 examples are longer than 19 tokens \(lines 19, 20\)"):
            train.split_examples(self.ROWS, 0.2, 19, False)
        self.assertEqual(train.split_examples(self.ROWS, 0, 19, True)[2], [19, 20])

    def test_one_example_is_trained_on(self):
        self.assertEqual([len(part) for part in train.split_examples(self.ROWS[:1], 0.5, 100, False)], [1, 0, 0])


class SessionTest(unittest.TestCase):
    def verdict(self, **changes):
        state = {"now": 1000.0, "deadline": 9000.0, "exits": {"a": None, "b": None}, "unsaved_since": 990.0,
                 "step_seconds": 900.0, "request": None, "waiting_since": None}
        return train.session_verdict(**{**state, **changes})

    def test_it_trains_on_while_there_is_time(self):
        self.assertIsNone(self.verdict())

    def test_it_stops_after_a_checkpoint_when_the_next_step_would_not_fit(self):
        self.assertEqual(self.verdict(deadline=1800.0), ("stop", "its time is up"))
        self.assertIsNone(self.verdict(deadline=1800.0, unsaved_since=500.0))  # a step is under way

    def test_a_request_waits_for_the_checkpoint_but_not_for_ever(self):
        self.assertEqual(self.verdict(request="asked for"), ("stop", "asked for"))
        self.assertIsNone(self.verdict(request="asked for", unsaved_since=500.0, waiting_since=800.0))
        outcome, why = self.verdict(now=5000.0, request="asked for", unsaved_since=500.0, waiting_since=800.0)
        self.assertEqual(outcome, "stop")
        self.assertIn("is lost", why)

    def test_how_the_trainer_ends(self):
        self.assertEqual(self.verdict(exits={"a": 0, "b": 0})[0], "finished")
        self.assertEqual(self.verdict(exits={"a": 0, "b": None}), None)
        self.assertEqual(self.verdict(exits={"a": None, "b": 137}), ("failed", "the trainer exited on b (137)"))

    def test_only_checkpoints_every_node_holds_count(self):
        def saved(step, generation="g"):
            return {"name": f"step-{step:06d}", "step": step, "generation": generation}
        found = train.complete_checkpoints([[saved(2), saved(1), saved(3)], [saved(1), saved(2, "other"), saved(3)],
                                            [saved(1), saved(2)]])
        self.assertEqual([c["step"] for c in found], [1])
        self.assertEqual(train.complete_checkpoints([]), [])

    def test_the_newest_two_and_the_best_are_kept(self):
        checkpoints = [{"name": f"step-{n:06d}", "step": n} for n in range(1, 6)]
        self.assertEqual(train.spent_checkpoints(checkpoints, {2: 0.4, 4: 0.5}), ["step-000001", "step-000003"])
        self.assertEqual(train.spent_checkpoints(checkpoints[:2], {}), [])


class RunTest(Folder):
    def problems(self, run):
        with mock.patch.object(train, "ROOT", self.root):
            return train.run_problems(run, ring_profile(), train_pin)

    def test_a_run_continues_only_with_what_it_was_checked_with(self):
        run = self.make_run()
        self.assertEqual(self.problems(run), [])
        self.assertEqual(self.problems({**run, "shape": "tp8-switched"}), ["it was checked for tp8-switched, not tp4-ring"])
        self.assertEqual(len(self.problems({**run, "trainer": {}, "base_model": {}})), 2)
        (self.root / train.RUNS / "demo" / "train.jsonl").write_text("changed\n")
        self.assertEqual(self.problems(run), ["train.jsonl is missing or changed"])

    def test_a_resumed_run_counts_each_step_once(self):
        self.make_run()
        out = self.root / train.RUNS / "demo" / "out"
        out.mkdir()
        (out / "metrics.jsonl").write_text('{"step": 0, "test/nll": 0.9}\n{"step": 1, "test/nll": 0.8}\n'
                                           '{"step": 1, "test/nll": 0.7}\n{"step": 2, "te')
        with mock.patch.object(train, "ROOT", self.root):
            self.assertEqual(train.held_out_losses(train.read_metrics("demo")), {0: 0.9, 1: 0.7})

    def test_the_trainer_leaves_out_the_head_the_server_refuses(self):
        run = self.make_run()
        self.assertEqual(train.total_steps(run), 6)
        arguments = train.train_arguments(run, train.pin(), "/model", "step-000004")
        self.assertIn("--no-train-unembed", arguments)
        self.assertEqual(arguments[-2:], ["--resume-from", "/runs/demo/out/checkpoints/step-000004"])
        self.assertNotIn("--resume-from", train.train_arguments(run, train.pin(), "/model", None))
        self.assertNotIn("--available-gib", arguments)

    def test_three_nodes(self):
        """Every shape of three trains with the settings its memory gate measures, over direct links."""
        source, options = train.pin(), ["--available-gib", "116", "--moe-chunk-tokens", "2048", "--ce-chunk-tokens", "1024"]
        run = self.make_run()
        for shape in ("tp3-triangle", "tp3-triangle-4k", "tp3-switched"):
            with self.subTest(shape):
                cluster = spark.read_cluster("config/cluster.json", shape)
                arguments = train.train_arguments({**run, "shape": shape}, source, "/model", None)
                self.assertEqual(arguments[-6:], options)
                gate = train.gate_arguments({"gate": "memory", "tokens": 8192}, cluster, TRIANGLE, source)
                self.assertEqual(gate[-8:], ["--seq-len", "8192", *options])
                gate = train.gate_arguments({"gate": "gradients"}, cluster, TRIANGLE, source)
                self.assertEqual(gate[-2:], ["--seq-len", "384"])
                settings = train.trainer_environment(cluster, TRIANGLE, TRIANGLE["nodes"][2], source["shapes"][shape])
                self.assertEqual((settings["RANK"], settings["WORLD_SIZE"]), ("2", "3"))
                self.assertEqual(settings["DSV41_ENGRAM_ON_DISK"], "1")
                self.assertNotIn("DSV41_RING_EXCHANGE", settings)

    def test_a_rank_gets_the_cluster_links_and_none_of_servings_settings(self):
        command = train.trainer_command(ring_profile(), RING, RING["nodes"][2], train_pin, ["gate0"])
        settings = dict(command[i + 1].split("=", 1) for i, word in enumerate(command) if word == "--env")
        self.assertEqual((settings["RANK"], settings["WORLD_SIZE"]), ("2", "4"))
        self.assertEqual(settings["DSV41_ENGRAM_ON_DISK"], "1")
        self.assertNotIn("DSV41_RING_EXCHANGE", settings)
        self.assertEqual(settings["SPARKNET_ROCE_TOPOLOGY"], "ring4")
        self.assertIn("SPARKNET_ROCE_PEER_HCAS", settings)
        self.assertEqual([key for key in settings if key.startswith(("VLLM_", "NCCL_", "TORCH_NCCL_"))], [])


class StepTest(Folder):
    """A lab step's containers never outlive it unnoticed."""

    def run_gate(self, problems):
        marker = self.root / "lab" / "training.json"
        step = {"kind": "train", "config": "config/cluster.json", "gate": "fabric", "out": "x"}
        with mock.patch.object(spark, "configuration", lambda args: ({}, {}, {})), \
                mock.patch.object(train, "_run_gate", side_effect=RuntimeError("boom")), \
                mock.patch.object(train, "stop_containers", lambda *a: problems):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                train.run_step(step, log=lambda text: None, marker=marker, request=lambda: None,
                               hold_lost=lambda: False)
        return marker

    def test_the_marker_goes_with_the_containers(self):
        self.assertFalse(self.run_gate([]).exists())

    def test_the_marker_stays_while_a_container_may_be_up(self):
        marker = self.run_gate(["dgx2: cannot remove spark-train"])
        self.assertEqual(json.loads(marker.read_text())["config"], "config/cluster.json")
        with mock.patch.object(spark, "configuration", lambda args: ({}, {}, {})), \
                mock.patch.object(train, "stop_containers", lambda *a: []):
            self.assertEqual(train.remove_leftovers(marker), [])
        self.assertFalse(marker.exists())

    def test_the_lab_stops_serving_first(self):
        steps = lab.plan({"experiment": "", "run": "train-demo", "jobs": [
            {"kind": "train", "config": "config/cluster.json", "name": "demo", "hours": 4}]})
        self.assertEqual([step["kind"] for step in steps], ["stop", "train"])
        self.assertIn("train demo for up to 4 h", lab.describe_step(steps[1]))


class ServeTest(unittest.TestCase):
    FOLDERS = {"step-000020": 20, "step-000040": 40, "final": 60}

    def choose(self, losses, wanted="best"):
        return train.choose_adapter(self.FOLDERS, losses, wanted)

    def test_the_best_on_the_held_out_examples(self):
        folder, why = self.choose({0: 0.5, 20: 0.3, 40: 0.4, 60: 0.35})
        self.assertEqual(folder, "step-000020")
        self.assertNotIn("no better", why)

    def test_it_says_when_training_did_not_help(self):
        self.assertIn("no better than the stock model", self.choose({0: 0.2, 20: 0.3})[1])

    def test_last_a_step_or_neither(self):
        self.assertEqual(self.choose({}, "last")[0], "final")
        self.assertEqual(self.choose({})[0], "final")
        self.assertEqual(self.choose({20: 0.1}, "40")[0], "step-000040")
        with self.assertRaisesRegex(SystemExit, "there are steps 20, 40, 60"):
            self.choose({}, "30")

    def test_the_profile_swaps_the_adapter_and_keeps_the_rest(self):
        digest = "a" * 64
        profile = train.adapter_profile("config/cluster.json", "tp4-ring", "demo", "stock-demo", digest)
        stock = ring_profile()
        served = train.recipe.overlay(profile, ring_profile())
        self.assertEqual(served["lora"], {"served_model_name": "stock-demo", "sha256": digest,
                                          "path": f"{{checkout}}/{train.RUNS}/demo/adapters/{digest[:12]}",
                                          "generation_defaults": None})
        replaced = stock["lora"]["served_model_name"]
        self.assertEqual(spark.served_model_names(served),
                         [n for n in spark.served_model_names(stock) if n != replaced] + ["stock-demo"])
        self.assertEqual([m for m in served["container"]["mounts"] if m[1] == "/lora"],
                         [[served["lora"]["path"], "/lora", "ro"]])


class QualificationHostFixesTest(Folder):
    def test_image_check_does_not_require_retired_tile_kernels_package(self):
        spec = importlib.util.spec_from_file_location("train_image_check", ROOT / "scripts" / "train_image_check.py")
        check = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(check)
        self.assertNotIn("tile_kernels.modeling.engram.engram_gate", check.NAMES)
        fake_modules = {
            mod: type("FakeMod", (), {attr: object() for attr in attrs})()
            for mod, attrs in check.NAMES.items()
        }
        with mock.patch.object(check.importlib, "import_module", side_effect=fake_modules.__getitem__):
            self.assertEqual(check.missing_names(), [])

    def test_sparknet_topology_package_import_is_thread_safe_when_cold(self):
        import concurrent.futures
        import threading
        import sparknet_topology

        upstreams = json.loads((ROOT / "upstreams.lock.json").read_text())
        _, revision = sparknet_topology.locked_source(upstreams)
        mod_name = f"_sparknet_topology_{revision[:12]}"
        # Warm disk checkout once, then evict in-memory caches to exercise concurrent cold import.
        first = sparknet_topology.package(upstreams)
        self.assertTrue(hasattr(first, "render") and hasattr(first, "nodes"))
        sparknet_topology._LOADED.pop(revision, None)
        sys.modules.pop(mod_name, None)
        sys.modules.pop(f"{mod_name}.nodes", None)
        sys.modules.pop(f"{mod_name}.render", None)

        barrier = threading.Barrier(8)

        def load_concurrently(_: int):
            barrier.wait(timeout=5)
            pkg = sparknet_topology.package(upstreams)
            return hasattr(pkg, "render") and hasattr(pkg, "nodes")

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            results = list(pool.map(load_concurrently, range(8)))
        self.assertEqual(results, [True] * 8)

    def test_require_head_accepts_ssh_alias_matching_local_boot_id_and_refuses_workers(self):
        cluster = {**ring_profile(), "deployment": {**ring_profile()["deployment"], "path": str(self.root)}}
        aliased_nodes = {
            "nodes": [
                {**TRIANGLE["nodes"][0], "name": "spark1", "head": True},
                {**TRIANGLE["nodes"][1], "name": "spark2", "head": False},
                {**TRIANGLE["nodes"][2], "name": "spark3", "head": False},
            ]
        }
        with mock.patch.object(train, "ROOT", self.root), \
                mock.patch.object(spark, "local_host_aliases", return_value={"gx10-head"}), \
                mock.patch.object(spark, "local_boot_id", return_value="boot-head-uuid"), \
                mock.patch.object(
                    spark, "run_ssh",
                    return_value=subprocess.CompletedProcess(("ssh",), 0, "boot-head-uuid\n", ""),
                ):
            train.require_head(cluster, aliased_nodes)

        # A worker node (different boot_id) and an off-cluster host (no boot_id) are both refused.
        with mock.patch.object(train, "ROOT", self.root), \
                mock.patch.object(spark, "local_host_aliases", return_value={"gx10-worker"}), \
                mock.patch.object(spark, "local_boot_id", return_value="boot-worker-uuid"), \
                mock.patch.object(
                    spark, "run_ssh",
                    return_value=subprocess.CompletedProcess(("ssh",), 0, "boot-head-uuid\n", ""),
                ):
            with self.assertRaisesRegex(SystemExit, "run this on spark1"):
                train.require_head(cluster, aliased_nodes)

        with mock.patch.object(train, "ROOT", self.root), \
                mock.patch.object(spark, "local_host_aliases", return_value={"macbook"}), \
                mock.patch.object(spark, "local_boot_id", return_value=None):
            with self.assertRaisesRegex(SystemExit, "run this on spark1"):
                train.require_head(cluster, aliased_nodes)


train_pin = train.pin()

if __name__ == "__main__":
    unittest.main()

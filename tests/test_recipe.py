"""One recipe for every shape: config/cluster.json resolves to the concrete
configurations that used to be separate files, and the shapes differ only where
the cabling or the memory per rank differs."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import recipe  # noqa: E402

ARCHIVE = ROOT / "experiments" / "2026-10-14-one-recipe"


def load(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text())


BUDGET_KEYS = ("adaptive_verification_cost_scale", "adaptive_verification_row_cost")
# Fabric settings sparknet renders from the node map; a recipe leaves them out.
RENDERED = ("NCCL_IB_HCA", "SPARKNET_ROCE_GID_INDEX")
# A recipe frozen for the tests of how recipes resolve, so a release does not move them;
# what production serves is tests/test_releases.py's.
FIXTURE = "tests/fixtures/cluster.json"
RELEASE_1025 = "releases/spark-ds41f-1025/cluster.json"
# Flags that change only what a response reports, added after the archived records.
REPORTING_ARGS = ("--enable-prompt-tokens-details", "--enable-per-request-metrics")
# The JIT monitor installs hooks and reports compiles; it computes nothing. spark-ds41f-1025
# turns it off: under TileLang it has nothing left to report.
MONITOR_ARGS = ("--jit-monitor-mode",)


def serving_arguments(cluster: dict) -> list[str]:
    """``serve_args`` without what selects the checkpoint and its sampling defaults (the
    model path and ``--override-generation-config``), without the draft budget's
    constant (r6x replaced the boot-timed cost model's scale with a row cost),
    without the reporting flags (#455 added the prompt-cache report) and without the JIT
    monitor's mode (off since spark-ds41f-1025)."""
    args = [arg for arg in cluster["serve_args"][1:] if arg not in REPORTING_ARGS]
    for flag in MONITOR_ARGS:
        if flag in args:
            at = args.index(flag)
            del args[at : at + 2]
    if "--override-generation-config" in args:
        at = args.index("--override-generation-config")
        del args[at : at + 2]
    if "--speculative-config" in args:
        at = args.index("--speculative-config") + 1
        speculative = json.loads(args[at])
        args[at] = json.dumps({k: v for k, v in speculative.items() if k not in BUDGET_KEYS})
    return args


CONTEXT_ARGS = ("--max-model-len", "--kv-cache-memory-bytes")


def argument(cluster: dict, flag: str) -> str:
    args = cluster["serve_args"]
    return args[args.index(flag) + 1]


def without_context(args: list[str]) -> list[str]:
    """``args`` without the context length and KV pool, the sizing r6x's TP3 1M changed."""
    out = list(args)
    for flag in CONTEXT_ARGS:
        if flag in out:
            at = out.index(flag)
            del out[at : at + 2]
    return out


def draft_budget(cluster: dict) -> dict:
    args = cluster["serve_args"]
    speculative = json.loads(args[args.index("--speculative-config") + 1])
    return {k: v for k, v in speculative.items() if k in BUDGET_KEYS}


def renamed(cluster: dict) -> dict:
    """A resolved profile of spark-ds41f-1022 under the names of the release after it."""
    out = json.loads(json.dumps(cluster))
    out["container"]["name"] = {"dsv41-karmic-kraken": "spark-ds41f"}[out["container"]["name"]]
    out["container"]["expected_labels"] = {
        key.replace("local.spark3.", "local.spark-ds41f.", 1): value
        for key, value in out["container"]["expected_labels"].items()}
    environment = {}
    for key, value in out["environment"].items():
        if key in ("PYTHONPATH", "SPARK3_DSPARK_PROFILE_TOKENS"):
            continue
        value = value.replace("/cache/kkref/jit/vllm-r5o", "/cache/spark-ds41f/jit/vllm")
        environment[key.replace("SPARK3_", "SPARK_DS41F_", 1)] = value.replace("/cache/kkref", "/cache/spark-ds41f")
    out["environment"] = environment
    return out


def load_spark():
    import spark_ds41f as spark

    return spark


def host_mounts(cluster: dict) -> dict:
    """``cluster`` with its mount sources as the paths the nodes get. The recipe names its
    cache ``{checkout}/cache`` (2026-10-26), the path the archived arms write out under
    ``{home}``: their ``deployment.path`` is ``{home}/projects/spark-ds41f``."""
    out = json.loads(json.dumps(cluster))
    host_path = load_spark().host_path
    out["container"]["mounts"] = [[host_path(out, source), *rest] for source, *rest in out["container"]["mounts"]]
    return out


class RecipeTest(unittest.TestCase):
    def setUp(self):
        self.recipe = load("config/cluster.json")

    def test_tp4_ring_was_r6ks_production_file(self):
        """The unification changed nothing for TP4: r6k's recipe, frozen at r6n's
        promotion, resolves to r6k's file."""
        resolved = recipe.resolve(load("experiments/2026-10-15-r6n/r6k/cluster.json"), "tp4-ring")
        expected = dict(load("experiments/2026-10-14-one-recipe/tp4-r6k-production.json"),
                        shape="tp4-ring", schema_version=1)
        self.assertEqual(resolved, expected)

    def test_tp4_ring_is_the_released_r6n_arm(self):
        """Promotion runs what the release measured: tp4-ring, frozen at r6s's TP3-only
        promotion, resolves to r6n's release arm, apart from the baseline, lock and
        reference that name it."""
        resolved = recipe.resolve(load("experiments/2026-10-16-r6s/r6n/cluster.json"), "tp4-ring")
        released = load_spark().read_cluster("experiments/2026-10-15-r6n/r6n-release.json")
        naming = ("promoted_baseline", "upstreams_config", "benchmark_reference", "shape", "notes")
        self.assertEqual({k: v for k, v in resolved.items() if k not in naming},
                         {k: v for k, v in released.items() if k not in naming})

    def test_the_image_cap_arm_changes_only_the_cap(self):
        """experiments/2026-10-26-site-landmines measures 4-32 images a request on one boot: the
        recipe (spark-ds41f-1025's) at tp3-triangle with 32 images a prompt and nothing else
        changed."""
        arm = load_spark().read_cluster("experiments/2026-10-26-site-landmines/image-cap-32-tp3.json")
        base = recipe.resolve(load(RELEASE_1025), "tp3-triangle")
        args = list(base["serve_args"])
        self.assertEqual(args[args.index("--limit-mm-per-prompt") + 1], '{"image":4}')
        args[args.index("--limit-mm-per-prompt") + 1] = '{"image":32}'
        self.assertEqual(arm["serve_args"], args)
        # An arm carries neither the recipe's shape nor its qualifying benchmark.
        skip = ("serve_args", "shape", "benchmark_reference", "notes")
        self.assertEqual({k: v for k, v in arm.items() if k not in skip},
                         {k: v for k, v in base.items() if k not in skip})

    def test_the_recipe_keeps_no_old_live_name(self):
        """No old name is left."""
        # Exempt the upstream Hugging Face GLP GGUF filename (glp.dsv41-flash-1214-GLP-40-L1-39.gguf).
        text = json.dumps(self.recipe).replace("glp.dsv41-flash-1214-", "glp.ds41-flash-1214-")
        for old in ("spark3", "SPARK3_", "kkref", "karmic", "dsv41-", "vllm-r5o", "PYTHONPATH"):
            self.assertNotIn(old, text)
        self.assertEqual(self.recipe["container"]["name"], "spark-ds41f")
        self.assertTrue(all(key.startswith("local.spark-ds41f.") for key in self.recipe["container"]["expected_labels"]))

    def test_r6x_frozen_at_1022_is_its_arms(self):
        """r6x's recipe, frozen at spark-ds41f-1022's promotion, resolves at each shape to r6x's
        arm there: its release arm on the ring (which extends the frozen r6v recipe) and its 1M
        arm on the triangle."""
        frozen = load("experiments/2026-10-22-spark-ds41f-1022/r6x/cluster.json")
        naming = ("promoted_baseline", "upstreams_config", "benchmark_reference", "shape", "notes")
        for shape, arm in (("tp4-ring", "experiments/2026-10-18-r6x/r6x-tp4-1017.json"),
                           ("tp3-triangle", "experiments/2026-10-19-r6x-tp3-1m/r6x-tp3-1m-1017.json")):
            resolved = recipe.resolve(frozen, shape)
            released = load_spark().read_cluster(arm)
            self.assertEqual({k: v for k, v in resolved.items() if k not in naming},
                             {k: v for k, v in released.items() if k not in naming}, shape)

    def test_1022_frozen_for_the_next_release_is_its_arms(self):
        """spark-ds41f-1022's recipe, frozen for the next release (which renames the container,
        labels, paths and variables), resolves at each shape to its release arm, and the
        previous release's and the next release's arms over image -1022-4 or -next-1 extend
        the frozen copy, so they keep booting those images under the names they read."""
        frozen_path = "experiments/2026-10-23-next-release/1022/cluster.json"
        frozen = load(frozen_path)
        self.assertEqual(frozen["upstreams_config"], "experiments/2026-10-23-next-release/1022/upstreams.lock.json")
        naming = ("promoted_baseline", "upstreams_config", "benchmark_reference", "shape", "notes")
        spark = load_spark()
        for shape in ("tp4-ring", "tp3-triangle"):
            arm = f"experiments/2026-10-22-spark-ds41f-1022/spark-ds41f-1022-{shape.split('-')[0]}.json"
            resolved = recipe.resolve(frozen, shape)
            released = spark.read_cluster(arm)
            self.assertEqual({k: v for k, v in resolved.items() if k not in naming},
                             {k: v for k, v in released.items() if k not in naming}, shape)
        arms = ["experiments/2026-10-22-spark-ds41f-1022/spark-ds41f-1022-tp4.json",
                "experiments/2026-10-22-spark-ds41f-1022/spark-ds41f-1022-tp3.json",
                "experiments/2026-10-23-next-release/candidate-tp4.json",
                "experiments/2026-10-23-next-release/rc-tp4.json",
                "experiments/2026-10-23-next-release/rc-tp3.json"]
        for arm in arms:
            self.assertEqual(load(arm)["extends"]["config"], frozen_path, arm)
        for path in ("experiments/2026-10-22-spark-ds41f-1022", "experiments/2026-10-23-next-release"):
            for file in sorted((ROOT / path).rglob("*.json")):
                if file.is_relative_to(ROOT / "experiments/2026-10-23-next-release/rc2"):
                    continue  # candidate 2 runs the renamed recipe on its own image
                data = json.loads(file.read_text())
                if isinstance(data, dict) and "extends" in data:
                    self.assertNotEqual(data["extends"].get("config"), "config/cluster.json", file)
        for arm in arms + ["experiments/2026-10-22-spark-ds41f-1022/spark-ds41f-1022-tp4-dev.json",
                           "experiments/2026-10-23-next-release/rc-tp4-dev.json"]:
            resolved = spark.read_cluster(arm)
            self.assertEqual(resolved["container"]["name"], "dsv41-karmic-kraken", arm)
            self.assertIn(resolved["container"]["image"], ("vllm-ds41f-kkref:19f2c20ed4d6-1022-4",
                                                           "vllm-ds41f-kkref:19f2c20ed4d6-next-1"), arm)
            self.assertEqual(resolved["environment"]["SPARK3_DSPARK_VOCAB_PARALLEL"], "1", arm)
            self.assertTrue(all(key.startswith("local.spark3.") for key in resolved["container"]["expected_labels"]))

    def test_candidate_6_on_the_triangle_is_its_ring_arm(self):
        """Candidate 6's triangle arm is its ring arm at tp3-triangle (one image, labels and
        lock), so the triangle qualifies the build the ring did, at the recipe's TP3 sizing.
        The triangle's budget is 8,192 from this release if it fits (owner, 2026-10-25), and
        the prepared 6,144 arm is the recipe at 6,144 exactly, so a promotion that falls back
        to it serves what was measured; the ring and the 4 KiB variant keep theirs."""
        rc6 = "experiments/2026-10-25-spark-ds41f-candidate/rc6"
        spark = load_spark()
        tp3, tp4 = (spark.read_cluster(f"{rc6}/rc-{shape}.json") for shape in ("tp3", "tp4"))
        candidate = load("experiments/2026-10-25-spark-ds41f-candidate/cluster.json")
        self.assertEqual({k: v for k, v in load(f"{rc6}/rc-tp3.json").items() if k != "notes"},
                         {**{k: v for k, v in load(f"{rc6}/rc-tp4.json").items() if k != "notes"},
                          "extends": {"config": "experiments/2026-10-25-spark-ds41f-candidate/cluster.json",
                                      "shape": "tp3-triangle"}})
        self.assertEqual(tp3["container"], tp4["container"])
        self.assertEqual(tp3["upstreams_config"], tp4["upstreams_config"])
        at_shape = recipe.resolve(candidate, "tp3-triangle")
        self.assertEqual(tp3["serve_args"], at_shape["serve_args"])
        self.assertEqual(tp3["environment"], at_shape["environment"])
        budgets = {"tp4-ring": ("16384", "16288"), "tp3-triangle": ("8192", "8144"),
                   "tp3-triangle-4k": ("4096", "4048")}
        self.assertEqual(set(candidate["shapes"]), set(budgets))
        for name, budget in budgets.items():
            values = recipe.values(candidate, recipe.shape_entry(candidate, name))
            self.assertEqual((values["max_num_batched_tokens"], values["long_prefill_token_threshold"]),
                             budget, name)
        self.assertEqual((argument(tp3, "--max-num-batched-tokens"), argument(tp3, "--long-prefill-token-threshold")),
                         budgets["tp3-triangle"])
        fallback = spark.read_cluster(f"{rc6}/rc-tp3-6144.json")
        at_6144 = json.loads(json.dumps(candidate))
        at_6144["shapes"]["tp3-triangle"]["sizing"]["max_num_batched_tokens"] = 6144
        self.assertEqual(fallback["serve_args"], recipe.resolve(at_6144, "tp3-triangle")["serve_args"])
        self.assertEqual({k for k in fallback if fallback[k] != tp3.get(k)}, {"serve_args", "notes"})
        self.assertEqual((argument(fallback, "--max-num-batched-tokens"),
                          argument(fallback, "--long-prefill-token-threshold")), ("6144", "6096"))
        for dev, base in (("rc-tp3-dev.json", tp3), ("rc-tp3-6144-dev.json", fallback)):
            resolved = spark.read_cluster(f"{rc6}/{dev}")
            self.assertEqual(resolved["environment"], {**base["environment"], "VLLM_SERVER_DEV_MODE": "1"}, dev)
            self.assertEqual(resolved["serve_args"], base["serve_args"], dev)

    def test_the_model_profile_mounts_the_selected_checkpoint(self):
        """Every shape mounts the recipe's model (1017: the hub, since its blobs link on into
        the hub's shared store, the snapshot served from inside it); an arm that sets
        another model serves it, whatever mounts it lists."""
        fixture = load(FIXTURE)
        self.assertEqual(fixture["model"], "v41-flash-1017")
        profile = fixture["models"]["v41-flash-1017"]
        for shape in ("tp3-triangle", "tp4-ring"):
            resolved = recipe.resolve(fixture, shape)
            self.assertEqual(resolved["container"]["mounts"][0], [profile["hub"], "/hub", "ro"])
            self.assertEqual(resolved["serve_args"][0], f"/hub/{profile['snapshot']}")
        base = recipe.resolve(fixture, "tp3-triangle")
        self.assertEqual(recipe.model_snapshot(base), f"{profile['hub']}/{profile['snapshot']}")
        # The original checkpoint: snapshot and blobs mounted, served from /models.
        arm = recipe.overlay({"extends": {}, "set": {"model": "v41-flash"}}, base)
        original = fixture["models"]["v41-flash"]
        mounts = arm["container"]["mounts"]
        self.assertEqual(mounts[:2], [[original["snapshot"], "/models", "ro"],
                                      [original["blobs"], "/blobs", "ro"]])
        self.assertEqual(mounts[2:], base["container"]["mounts"][1:])
        self.assertEqual(arm["serve_args"][0], "/models")
        self.assertEqual(arm["serve_args"][1:], base["serve_args"][1:])
        # And back: an arm over it that sets 1017 serves from the hub again.
        back = recipe.overlay({"extends": {}, "set": {"model": fixture["model"]}}, arm)
        self.assertEqual(back["container"]["mounts"], base["container"]["mounts"])
        self.assertEqual(back["serve_args"], base["serve_args"])
        with self.assertRaises(SystemExit):
            recipe.overlay({"extends": {}, "set": {"model": "nonexistent"}}, base)
        # An arm that lists its own mounts (an overlay of changed files) still serves its
        # model: the list replaces the base's, so the model's mounts are put back first.
        extra = ["{home}/overlay/moe.py", "/opt/spark-ds41f/candidate/vllm/moe.py", "ro"]
        listed = recipe.overlay({"extends": {}, "set": {"container": {"mounts": [
            ["{home}/projects/spark-ds41f/cache", "/cache", "rw"], extra]}}}, base)
        self.assertEqual(listed["container"]["mounts"],
                         [[profile["hub"], "/hub", "ro"], ["{home}/projects/spark-ds41f/cache", "/cache", "rw"],
                          extra])
        self.assertEqual(listed["serve_args"], base["serve_args"])

    def test_generation_defaults_render_as_override_generation_config(self):
        """The recipe's sampling defaults (DeepSeek's for 1017) render once, beside
        --generation-config; an arm merges its own values into them."""
        self.assertEqual(self.recipe["generation_defaults"], {"temperature": 1.0, "top_p": 1.0})
        arm = recipe.resolve(self.recipe, "tp3-triangle")
        args = arm["serve_args"]
        at = args.index("--generation-config")
        self.assertEqual(args[at + 2 : at + 4],
                         ["--override-generation-config", '{"temperature":1.0,"top_p":1.0}'])
        self.assertEqual(args.count("--override-generation-config"), 1)
        # An arm over that one merges its values (as every overlay merges a dictionary)
        # and replaces the flag rather than repeating it.
        again = recipe.overlay({"extends": {}, "set": {"generation_defaults": {"temperature": 0.6}}}, arm)
        self.assertEqual(again["serve_args"].count("--override-generation-config"), 1)
        self.assertIn('{"temperature":0.6,"top_p":1.0}', again["serve_args"])

    def test_tp3_keeps_its_cabling_and_sizing(self):
        """TP3 keeps what the triangle and its memory need, and nothing else of r6h (through
        spark-ds41f-1025)."""
        release = load(RELEASE_1025)
        resolved = recipe.resolve(release, "tp3-triangle")
        old = load("experiments/2026-10-14-one-recipe/tp3-r6h-production.json")
        # Since r6x the triangle serves 1M with a 4.90625 GiB pool (the expert scale codes freed
        # the memory); everything else of r6h's sizing, drafts and capture ladder stays.
        self.assertEqual(argument(resolved, "--max-model-len"), "1048576")
        self.assertEqual(argument(resolved, "--kv-cache-memory-bytes"), "5268045824")
        # spark-ds41f-1025 doubled the long-prefill budget to 8,192; the release after it serves
        # 6,144 for shorter stalls beside a long prompt (owner, 2026-10-27).
        self.assertEqual(argument(resolved, "--max-num-batched-tokens"), "6144")
        self.assertEqual(argument(resolved, "--long-prefill-token-threshold"), "6096")

        def without_budget(args):
            out = list(args)
            for flag in ("--max-num-batched-tokens", "--long-prefill-token-threshold"):
                del out[out.index(flag) : out.index(flag) + 2]
            return out

        self.assertEqual(without_budget(without_context(serving_arguments(resolved))),
                         without_budget(without_context(serving_arguments(old))))
        self.assertEqual(resolved["fabric"], old["fabric"])
        for key, value in old["environment"].items():
            if key in RENDERED:
                continue
            if key.startswith("NCCL_") or key in ("SPARKNET_ROCE_ALLGATHER_MAX_BYTES", "SPARK3_DISPLAY_CARVEOUT_WEIGHTS"):
                self.assertEqual(resolved["environment"].get(key.replace("SPARK3_", "SPARK_DS41F_", 1)), value, key)
        tp4 = recipe.resolve(release, "tp4-ring")
        self.assertEqual(resolved["container"], tp4["container"])  # one image and run arguments for every shape
        # Every shape budgets drafts by the row cost; nothing is timed at boot (since r6x).
        self.assertEqual(draft_budget(resolved), {"adaptive_verification_row_cost": 0.035})
        self.assertEqual(draft_budget(tp4), draft_budget(resolved))
        # spark-ds41f-1025 was released on the ring, then qualified on the triangle (2026-10-25).
        self.assertEqual(resolved["benchmark_reference"], "manifests/suites/2026-10-25-spark-ds41f-1025-tp3")
        self.assertEqual(tp4["benchmark_reference"], "manifests/suites/2026-10-25-spark-ds41f-1025-tp4")
        self.assertNotIn("benchmark_reference", recipe.resolve(release, "tp3-triangle-4k"))  # not benched

    def test_every_shape_reports_prompt_cache_hits(self):
        """Prefix caching reuses cached blocks; --enable-prompt-tokens-details reports the reuse
        in every response's usage.prompt_tokens_details (cached_tokens), and
        --enable-per-request-metrics reports per-request timings in metrics."""
        for name in self.recipe["shapes"]:
            args = recipe.resolve(self.recipe, name)["serve_args"]
            self.assertEqual(args.count("--enable-prefix-caching"), 1, name)
            self.assertEqual(args.count("--enable-prompt-tokens-details"), 1, name)
            self.assertEqual(args.count("--enable-per-request-metrics"), 1, name)

    def test_only_the_cabling_and_memory_differ_between_shapes(self):
        tp3, tp4 = (recipe.resolve(self.recipe, name) for name in ("tp3-triangle", "tp4-ring"))
        different = {key for key in set(tp3["environment"]) | set(tp4["environment"])
                     if tp3["environment"].get(key) != tp4["environment"].get(key)}
        allowed = {key for key in different if key.startswith("NCCL_")} | {
            "SPARKNET_ROCE_DIRECT_MESH_MB",
        }
        self.assertEqual(different, allowed)
        for name, entry in self.recipe["shapes"].items():
            self.assertTrue(entry.get("notes"), f"shape {name} says why it differs")

    def test_derived_values_follow_streams_and_drafts(self):
        self.assertEqual(recipe.capture_sizes(48), [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32, 40, 48])
        self.assertEqual(recipe.capture_sizes(96)[-6:], [56, 64, 72, 80, 88, 96])
        values = recipe.values(self.recipe, recipe.shape_entry(self.recipe, "tp4-ring"))
        self.assertEqual(values["max_cudagraph_capture_size"], "192")
        self.assertEqual(values["long_prefill_token_threshold"], "18432")
        self.assertEqual(values["tensor_parallel_size"], "4")
        self.assertEqual(values["engram_on_disk"], "true")
        self.assertEqual(values["engram_table_memory"], "disk")

    def test_engram_on_disk_is_true_for_all_shapes(self):
        """All shapes explicitly set engram_on_disk (`table_memory="disk"` or `"device"`),
        and an overlay can toggle engram_on_disk either way."""
        self.assertIs(self.recipe["engram_on_disk"], True)
        expected = {
            "tp1": True,
            "tp2-direct": True,
            "tp2-switched": True,
            "tp3-triangle": True,
            "tp3-switched": True,
            "tp3-triangle-4k": True,
            "tp4-ring": True,
            "tp4-switched": True,
            "tp5-switched": True,
            "tp6-switched": False,
            "tp7-switched": False,
            "tp8-switched": False,
            "pp2-tp2-ring": True,
            "pp2-tp2-switched": True,
            "pp2-tp3-switched": True,
            "pp2-tp4-switched": True,
        }
        self.assertEqual(set(self.recipe["shapes"]), set(expected))
        for name, on_disk in expected.items():
            self.assertIs(self.recipe["shapes"][name]["engram_on_disk"], on_disk, name)
            entry = recipe.shape_entry(self.recipe, name)
            self.assertIs(recipe.engram_on_disk(self.recipe, entry), on_disk, name)
            resolved = recipe.resolve(self.recipe, name)
            self.assertNotIn("engram_on_disk", resolved)
            engram = json.loads(argument(resolved, "--engram-config"))
            self.assertEqual(engram["table_memory"], "disk" if on_disk else "device", name)
            self.assertEqual(engram["projection_tp"], True, name)
        # An overlay arm can toggle engram_on_disk either way.
        tp4 = recipe.resolve(self.recipe, "tp4-ring")
        off_arm = recipe.overlay({"extends": {}, "set": {"engram_on_disk": False}}, tp4)
        self.assertEqual(json.loads(argument(off_arm, "--engram-config"))["table_memory"], "device")
        self.assertNotIn("engram_on_disk", off_arm)
        on_arm = recipe.overlay({"extends": {}, "set": {"engram_on_disk": True}}, off_arm)
        self.assertEqual(json.loads(argument(on_arm, "--engram-config"))["table_memory"], "disk")
        with self.assertRaisesRegex(SystemExit, "engram_on_disk must be a boolean"):
            recipe.overlay({"extends": {}, "set": {"engram_on_disk": "no"}}, tp4)

    def test_ending_the_ladder_at_its_rows_keeps_every_shapes_serve_args(self):
        """The capture ladder ends at streams x (1 + drafts) even when that falls between two of
        its steps (#434). Every shape renders its exact stream count, capture mode, and ladder."""
        def previous_ladder(max_size):  # the ladder before #434, which could stop below max_size
            ladder = [1, 2, 3, 4, 6, 8, *range(12, 33, 4), *range(40, max_size + 1, 8)]
            return [size for size in ladder if size <= max_size]

        piecewise_24 = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24]
        piecewise_32 = piecewise_24 + [28, 32]
        triangle = piecewise_32 + [40, 48]
        piecewise_64 = triangle + [56, 64]
        triangle_16 = triangle + list(range(56, 97, 8))
        tp4_ladder = triangle + list(range(56, 193, 8))
        expected = {
            "tp4-ring": ("32", "192", tp4_ladder, "18432", "FULL_AND_PIECEWISE"),
            "tp4-switched": ("32", "192", tp4_ladder, "16384", "FULL_AND_PIECEWISE"),
            "tp5-switched": ("32", "192", tp4_ladder, "32768", "FULL_AND_PIECEWISE"),
            "tp6-switched": ("32", "192", tp4_ladder, "24576", "FULL_AND_PIECEWISE"),
            "tp7-switched": ("32", "192", tp4_ladder, "32768", "FULL_AND_PIECEWISE"),
            "tp8-switched": ("32", "192", tp4_ladder, "32768", "FULL_AND_PIECEWISE"),
            "tp3-triangle": ("16", "96", triangle_16, "15360", "FULL_AND_PIECEWISE"),
            "tp3-switched": ("16", "96", triangle_16, "15360", "FULL_AND_PIECEWISE"),
            "tp3-triangle-4k": ("8", "48", triangle, "4096", "FULL_AND_PIECEWISE"),
            "tp2-direct": ("8", "64", piecewise_64, "16384", "PIECEWISE"),
            "tp2-switched": ("8", "64", piecewise_64, "16384", "PIECEWISE"),
            "tp1": ("4", "32", piecewise_32, "4096", "PIECEWISE"),
            "pp2-tp2-ring": ("32", "192", tp4_ladder, "16384", "FULL_AND_PIECEWISE"),
            "pp2-tp2-switched": ("32", "192", tp4_ladder, "16384", "FULL_AND_PIECEWISE"),
            "pp2-tp3-switched": ("32", "192", tp4_ladder, "24576", "FULL_AND_PIECEWISE"),
            "pp2-tp4-switched": ("32", "192", tp4_ladder, "32768", "FULL_AND_PIECEWISE"),
        }
        self.assertEqual(set(self.recipe["shapes"]), set(expected))
        for name, (streams, largest, ladder, threshold, mode) in expected.items():
            resolved = recipe.resolve(self.recipe, name)
            with mock.patch.object(recipe, "capture_sizes", previous_ladder):
                self.assertEqual(resolved, recipe.resolve(self.recipe, name), name)
            self.assertEqual(argument(resolved, "--max-num-seqs"), streams, name)
            self.assertEqual(argument(resolved, "--max-cudagraph-capture-size"), largest, name)
            self.assertEqual(argument(resolved, "--compilation-config"),
                             f'{{"cudagraph_mode":"{mode}","custom_ops":["all"],'
                             f'"cudagraph_capture_sizes":{json.dumps(ladder, separators=(",", ":"))}}}', name)
            self.assertEqual(argument(resolved, "--long-prefill-token-threshold"), threshold, name)
            self.assertEqual(argument(resolved, "--distributed-executor-backend"),
                             "uni" if name == "tp1" else "mp", name)
            self.assertEqual(recipe.capture_problems(resolved), ([], []), name)

    def test_a_stream_count_between_ladder_steps_renders_a_consistent_pair(self):
        """Six streams of 1 + 5 rows are 36, between the ladder's 32 and 40: the ladder ends at
        36, as --max-cudagraph-capture-size does (#434 booted into vLLM's 36-versus-32 refusal)."""
        six = json.loads(json.dumps(self.recipe))
        six["shapes"]["tp3-triangle"]["sizing"]["max_num_seqs"] = 6
        six["shapes"]["tp3-triangle-4k"]["sizing"]["max_num_seqs"] = 6
        for name in ("tp3-triangle", "tp3-triangle-4k"):
            resolved = recipe.resolve(six, name)
            ladder = json.loads(argument(resolved, "--compilation-config"))["cudagraph_capture_sizes"]
            self.assertEqual(argument(resolved, "--max-num-seqs"), "6", name)
            self.assertEqual(argument(resolved, "--max-cudagraph-capture-size"), "36", name)
            self.assertEqual(ladder, [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36], name)
            self.assertEqual(argument(resolved, "--long-prefill-token-threshold"),
                             {"tp3-triangle": "15420", "tp3-triangle-4k": "4108"}[name], name)
            self.assertEqual(recipe.capture_problems(resolved), ([], []), name)
        # Every stream count from 1 to 32, at every draft count up to 7, ends where it should.
        for drafts in range(8):
            for streams in range(1, 33):
                rows = streams * (1 + drafts)
                ladder = recipe.capture_sizes(rows)
                self.assertEqual(ladder[-1], rows)
                self.assertEqual(ladder, sorted(set(ladder)))

    def test_doctor_names_the_stream_count_when_a_profile_overrides_the_ladder(self):
        """A profile that writes its own serve_args can change --max-num-seqs and leave the
        ladder behind. A ladder that does not end at --max-cudagraph-capture-size is an error
        (vLLM refuses it); one that ends below streams x (1 + drafts) is a warning, and one
        that ends above it is fine (mixed prefill steps use its larger graphs)."""
        spark = load_spark()
        base = recipe.resolve(self.recipe, "tp3-triangle")

        def profile(streams, largest, ladder):
            cluster = json.loads(json.dumps(base))
            args = cluster["serve_args"]
            args[args.index("--max-num-seqs") + 1] = str(streams)
            args[args.index("--max-cudagraph-capture-size") + 1] = str(largest)
            at = args.index("--compilation-config") + 1
            compilation = json.loads(args[at])
            compilation["cudagraph_capture_sizes"] = ladder
            args[at] = json.dumps(compilation)
            return cluster

        def capture_findings(cluster):
            nodes = load("config/nodes.example.json")
            with mock.patch.object(spark, "tracked_secret_problems", return_value=[]):
                findings = spark.local_doctor(cluster, nodes, load("upstreams.lock.json"))
            return [f for f in findings if "sizing.max_num_seqs" in f]

        to_32 = recipe.capture_sizes(32)
        # #434: six streams' maximum (36) over a ladder that stops at 32.
        refused = profile(6, 36, to_32)
        errors, warnings = recipe.capture_problems(refused)
        self.assertEqual(warnings, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("sizing.max_num_seqs (6) x (1 + 5 drafts) = 36 rows", errors[0])
        self.assertIn("end at 32 and --max-cudagraph-capture-size is 36", errors[0])
        (finding,) = capture_findings(refused)
        self.assertNotIsInstance(finding, spark.Warn)
        # Ten streams (60 rows) under eight streams' ladder boot, and their full decode steps
        # run without a graph.
        stale = profile(10, 48, recipe.capture_sizes(48))
        errors, warnings = recipe.capture_problems(stale)
        self.assertEqual(errors, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn("up to 48 rows, below sizing.max_num_seqs (10) x (1 + 5 drafts) = 60 rows", warnings[0])
        (finding,) = capture_findings(stale)
        self.assertIsInstance(finding, spark.Warn)
        # Six streams under eight streams' ladder are consistent: vLLM boots and every step fits.
        self.assertEqual(recipe.capture_problems(profile(6, 48, recipe.capture_sizes(48))), ([], []))
        # The recipe's own rendering is consistent.
        self.assertEqual(capture_findings(base), [])

    def test_each_shape_pins_its_prefill_budget(self):
        """Each shape's long-prefill budget is its own sweep's answer: changing one must not move
        another. The threshold is the budget less streams x (1 + drafts)."""
        expected = {"tp4-ring": ("18624", "18432"), "tp4-switched": ("16576", "16384"),
                    "tp5-switched": ("32960", "32768"), "tp6-switched": ("24768", "24576"),
                    "tp7-switched": ("32960", "32768"), "tp8-switched": ("32960", "32768"),
                    "tp3-triangle": ("15456", "15360"), "tp3-switched": ("15456", "15360"),
                    "tp3-triangle-4k": ("4144", "4096"),
                    "tp2-direct": ("16448", "16384"), "tp2-switched": ("16448", "16384"),
                    "tp1": ("4128", "4096"),
                    "pp2-tp2-ring": ("16576", "16384"), "pp2-tp2-switched": ("16576", "16384"),
                    "pp2-tp3-switched": ("24768", "24576"), "pp2-tp4-switched": ("32960", "32768")}
        self.assertEqual(set(self.recipe["shapes"]), set(expected))
        for name, budget in expected.items():
            values = recipe.values(self.recipe, recipe.shape_entry(self.recipe, name))
            self.assertEqual((values["max_num_batched_tokens"], values["long_prefill_token_threshold"]),
                             budget, name)

    def test_a_variant_is_qualified_on_its_own(self):
        fixture = load(FIXTURE)
        resolved = recipe.resolve(fixture, "tp3-triangle-4k")
        old = load("experiments/2026-10-14-one-recipe/tp3-4k-r6h.json")
        old["serve_args"] = list(old["serve_args"])
        old["serve_args"][old["serve_args"].index("--load-format") + 1] = "safetensors"
        self.assertEqual(resolved["host"]["kernel"], old["host"]["kernel"])
        self.assertEqual(serving_arguments(resolved), serving_arguments(old))
        self.assertNotIn("benchmark_reference", resolved)
        qualified = dict(fixture)
        qualified["shapes"] = dict(fixture["shapes"])
        qualified["shapes"]["tp3-triangle"] = dict(fixture["shapes"]["tp3-triangle"], benchmark_reference="x.json")
        self.assertNotIn("benchmark_reference", recipe.resolve(qualified, "tp3-triangle-4k"))

    def test_a_site_that_names_no_shape_gets_the_recipes_default(self):
        """tp4-ring is the default; the site's config/site.json, then --shape, override it."""
        self.assertEqual(self.recipe["default_shape"], "tp4-ring")
        self.assertIn(self.recipe["default_shape"], self.recipe["shapes"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(recipe.chosen_shape(self.recipe, root), "tp4-ring")
            (root / "config").mkdir()
            (root / recipe.SITE_FILE).write_text(json.dumps({"shape": "tp3-triangle"}))
            self.assertEqual(recipe.chosen_shape(self.recipe, root), "tp3-triangle")
            self.assertEqual(recipe.chosen_shape(self.recipe, root, "tp3-triangle-4k"), "tp3-triangle-4k")

    def test_a_site_names_its_own_values_without_a_commit(self):
        """config/site.json's `set` replaces the few recipe values that name a site."""
        settings = {
            "distributed": {"master_addr": "192.0.2.10"},
            "deployment": {"repository": "https://example.invalid/fork.git", "branch": "site"},
            "environment": {"NCCL_SOCKET_IFNAME": "eno1"},
            "host": {"fan_control": False},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(recipe.site_settings(root), {})
            (root / "config").mkdir()
            (root / recipe.SITE_FILE).write_text(json.dumps({"shape": "tp3-triangle", "set": settings}))
            self.assertEqual(recipe.site_shape(root), "tp3-triangle")
            self.assertEqual(recipe.site_settings(root), settings)
        base = recipe.resolve(self.recipe, "tp3-triangle")
        sited = recipe.with_site_settings(base, settings)
        self.assertEqual(sited["distributed"]["master_addr"], "192.0.2.10")
        self.assertEqual(sited["deployment"]["branch"], "site")
        self.assertEqual(sited["deployment"]["path"], base["deployment"]["path"])
        self.assertEqual(sited["environment"]["NCCL_SOCKET_IFNAME"], "eno1")
        # A unit whose firmware the fan driver refuses: the site says so, without a commit.
        self.assertIs(sited["host"]["fan_control"], False)
        self.assertEqual(sited["host"]["home"], base["host"]["home"])
        self.assertEqual(sited["serve_args"], base["serve_args"])
        self.assertIs(recipe.with_site_settings(base, {}), base)

    def test_a_site_file_cannot_change_what_is_served(self):
        for site in (
            {"shape": "tp4-ring", "set": {"environment": {"VLLM_L2_PREFETCH_GRID": "2"}}},
            {"shape": "tp4-ring", "set": {"serve_args": ["--max-num-seqs", "64"]}},
            {"shape": "tp4-ring", "set": {"distributed": {"master_addr": ""}}},
            {"shape": "tp4-ring", "set": {"host": {"fan_control": "false"}}},
            {"shape": "tp4-ring", "set": {"host": {"home": False}}},
            {"shape": "tp4-ring", "model": "other"},
        ):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "config").mkdir()
                (root / recipe.SITE_FILE).write_text(json.dumps(site))
                with self.assertRaises(SystemExit):
                    recipe.site_settings(root)

    def test_site_file_allows_and_validates_ced_replay_window(self):
        """config/site.json may override VLLM_DS41_CED_REPLAY_WINDOW with an integer string >= 128."""
        settings = {"environment": {"VLLM_DS41_CED_REPLAY_WINDOW": "256"}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / recipe.SITE_FILE).write_text(json.dumps({"shape": "tp4-ring", "set": settings}))
            self.assertEqual(recipe.site_settings(root), settings)
        base = recipe.resolve(self.recipe, "tp4-ring")
        sited = recipe.with_site_settings(base, settings)
        self.assertEqual(sited["ced"]["replay_window"], 256)
        self.assertNotIn("VLLM_DS41_CED_REPLAY_WINDOW", sited["environment"])
        for bad in ("0", "64", "127", "-128", "abc", "", 256):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "config").mkdir()
                (root / recipe.SITE_FILE).write_text(
                    json.dumps({"shape": "tp4-ring", "set": {"environment": {"VLLM_DS41_CED_REPLAY_WINDOW": bad}}})
                )
                with self.assertRaises(SystemExit):
                    recipe.site_settings(root)

    def test_the_helper_resolves_the_default_shape_when_the_site_names_none(self):
        spark = load_spark()
        with mock.patch.object(spark.cluster_recipe, "site_shape", return_value=None):
            self.assertEqual(spark.read_cluster("config/cluster.json")["shape"], "tp4-ring")

    def test_the_default_is_not_part_of_a_resolved_configuration(self):
        for name in self.recipe["shapes"]:
            self.assertNotIn("default_shape", recipe.resolve(self.recipe, name))

    def test_shapes_hold_only_shape_settings(self):
        bad = dict(self.recipe)
        bad["shapes"] = {"odd": {"nodes": 3, "fabric": {}, "sizing": {}, "container": {}}}
        with self.assertRaises(SystemExit):
            recipe.resolve(bad, "odd")
        repeated = dict(self.recipe)
        repeated["shapes"] = dict(self.recipe["shapes"])
        repeated["shapes"]["tp4-ring"] = dict(self.recipe["shapes"]["tp4-ring"],
                                              environment={"VLLM_L2_PREFETCH_GRID": "2"})
        with self.assertRaises(SystemExit):
            recipe.resolve(repeated, "tp4-ring")
        with self.assertRaises(SystemExit):
            recipe.resolve(self.recipe, "tp5-star")

    def test_no_other_cluster_files(self):
        """One recipe: no per-shape copies beside it."""
        self.assertEqual(sorted(p.name for p in (ROOT / "config").glob("cluster*.json")), ["cluster.json"])

    def test_all_switched_shapes_use_direct_fabric_profile(self):
        """Every switched shape (tp2-switched through tp8-switched) uses the switched RoCE
        profile (8 NCCL channels, 2 MiB NCCL buffers, cuMem off, 4 MiB one-shot all-gather and
        collective caps, NCCL 2.32.3 disabled-feature flags), strips ring-only controls, and
        declares the switched profile explicitly on the switched base shapes."""
        switched_base_env = {
            "NCCL_BUFFSIZE": "2097152",
            "NCCL_COLLNET_ENABLE": "0",
            "NCCL_CUMEM_ENABLE": "0",
            "NCCL_GIN_ENABLE": "0",
            "NCCL_MAX_NCHANNELS": "8",
            "NCCL_MNNVL_ENABLE": "0",
            "NCCL_PAT_ENABLE": "0",
            "NCCL_RMA_DISABLE": "1",
            "NCCL_RUNTIME_CONNECT": "1",
            "SPARKNET_ROCE_ALLGATHER_MAX_BYTES": "4194304",
            "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES": "16777216",
        }
        self.assertEqual(
            self.recipe["shapes"]["tp3-switched"].get("environment"),
            switched_base_env,
            "tp3-switched",
        )
        self.assertEqual(
            self.recipe["shapes"]["tp4-switched"].get("environment"),
            {**switched_base_env, "SPARKNET_ROCE_DIRECT_MESH_MB": "416"},
            "tp4-switched",
        )
        self.assertEqual(
            self.recipe["shapes"]["tp2-switched"].get("environment"),
            switched_base_env,
            "tp2-switched",
        )
        self.assertEqual(
            recipe.shape_entry(self.recipe, "tp2-switched")["expert_offload"]["global_slots"],
            10240,
        )
        switched_shapes = (
            "tp2-switched",
            "tp3-switched",
            "tp4-switched",
            "tp5-switched",
            "tp6-switched",
            "tp7-switched",
            "tp8-switched",
        )
        explicit_kept = set(switched_base_env)
        resolved_envs = {}
        for name in switched_shapes:
            resolved = recipe.resolve(self.recipe, name)
            self.assertEqual(
                resolved["fabric"],
                {"transport": "oneshot-switched", "topology": "switched"},
                name,
            )
            env = resolved["environment"]
            resolved_envs[name] = env
            for key, value in switched_base_env.items():
                self.assertEqual(env[key], value, (name, key))
            for key in recipe.SWITCHED_STRIP_RING_KEYS:
                if key in explicit_kept:
                    self.assertEqual(env[key], switched_base_env[key], (name, key))
                else:
                    self.assertNotIn(key, env, (name, key))
        tp4_env = resolved_envs["tp4-switched"]
        expected_mesh = {
            "tp5-switched": "640",
            "tp6-switched": "608",
            "tp7-switched": "704",
            "tp8-switched": "800",
        }
        for name, mesh_mb in expected_mesh.items():
            self.assertEqual(
                resolved_envs[name],
                {**tp4_env, "SPARKNET_ROCE_DIRECT_MESH_MB": mesh_mb},
                name,
            )
        self.assertEqual(resolved_envs["tp3-switched"], tp4_env)
        tp2_resolved = recipe.resolve(self.recipe, "tp2-switched")
        tp2_additional = json.loads(
            tp2_resolved["serve_args"][tp2_resolved["serve_args"].index("--additional-config") + 1]
        )
        self.assertAlmostEqual(tp2_additional["dead_rows_tau"], 0.25)
        self.assertEqual(resolved_envs["tp2-switched"]["VLLM_USE_BREAKABLE_CUDAGRAPH"], "1")
        tp2_diff = {
            "SPARK_DS41F_DSPARK_DEAD_ROWS_TAU",
            "VLLM_USE_BREAKABLE_CUDAGRAPH",
            "SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES",
            "SPARKNET_ROCE_DIRECT_MESH_MB",
        }
        self.assertEqual(
            {k: v for k, v in resolved_envs["tp2-switched"].items()
             if not k.startswith("VLLM_DS41_EXPERT_") and k not in tp2_diff},
            {k: v for k, v in resolved_envs["tp3-switched"].items()
             if k not in tp2_diff},
        )
        # Mutating tp3-triangle's environment does not move tp3-switched's direct profile.
        mutated = json.loads(json.dumps(self.recipe))
        mutated["shapes"]["tp3-triangle"]["environment"].update({
            "NCCL_BUFFSIZE": "4194304",
            "NCCL_CUMEM_ENABLE": "1",
            "NCCL_MAX_NCHANNELS": "4",
            "SPARKNET_ROCE_ALLGATHER_MAX_BYTES": "2097152",
            "NCCL_ALGO": "Ring",
        })
        tp3_sw_mut = recipe.resolve(mutated, "tp3-switched")["environment"]
        for key, value in switched_base_env.items():
            self.assertEqual(tp3_sw_mut[key], value, key)
        self.assertNotIn("NCCL_ALGO", tp3_sw_mut)



class OverlayTest(unittest.TestCase):
    """Experiment arms hold only what they change over the configuration they extend."""

    def test_an_overlay_sets_unsets_and_is_not_production(self):
        base = recipe.resolve(load("config/cluster.json"), "tp4-ring")
        arm = {"notes": "arm note",
               "extends": {"config": "config/cluster.json", "shape": "tp4-ring"},
               "set": {"container": {"image": "x:y"}, "environment": {"NEW": "1"}},
               "unset": ["environment.SPARKNET_ROCE_TIMEOUT_MS"]}
        resolved = recipe.overlay(arm, base)
        self.assertEqual(resolved["notes"], "arm note")
        self.assertNotIn("notes", recipe.overlay({"extends": {}}, resolved))
        self.assertEqual(resolved["container"]["image"], "x:y")
        self.assertEqual(resolved["container"]["name"], base["container"]["name"])  # merged, not replaced
        self.assertEqual(resolved["environment"]["NEW"], "1")
        self.assertNotIn("SPARKNET_ROCE_TIMEOUT_MS", resolved["environment"])
        self.assertNotIn("shape", resolved)
        self.assertNotIn("benchmark_reference", resolved)
        with self.assertRaises(SystemExit):
            recipe.overlay({"extends": {}, "unset": ["environment.NOT_THERE"]}, base)
        with self.assertRaises(SystemExit):
            recipe.overlay({"extends": {}, "container": {}}, base)

    def test_unset_removes_a_dotted_key_inside_a_dict_target(self):
        # An image label key holds dots itself; the longest key the target holds is removed.
        base = recipe.resolve(load("releases/spark-ds41f-1126/cluster.json"), "tp4-ring")
        label = "local.spark-ds41f.tile_kernels.tree"
        self.assertIn(label, base["container"]["expected_labels"])
        cluster = recipe.overlay(
            {"extends": {"config": "releases/spark-ds41f-1126/cluster.json", "shape": "tp4-ring"},
             "unset": [f"container.expected_labels.{label}"]},
            base,
        )
        self.assertNotIn(label, cluster["container"]["expected_labels"])
        self.assertIn("local.spark-ds41f.vllm.tree", cluster["container"]["expected_labels"])
        self.assertIn(label, base["container"]["expected_labels"])  # the base is not changed
        with self.assertRaises(SystemExit):
            recipe.overlay({"extends": {}, "unset": ["container.expected_labels.local.spark-ds41f.nothing.tree"]},
                           base)

    def test_serve_options_change_one_value_and_follow_every_other_argument(self):
        base = recipe.resolve(load(FIXTURE), "tp3-triangle")
        arm = {"extends": {"config": FIXTURE, "shape": "tp3-triangle"},
               "serve_options": {"--load-format": "direct"}}
        args = recipe.overlay(arm, base)["serve_args"]
        at = base["serve_args"].index("--load-format") + 1
        self.assertEqual(args[at], "direct")
        self.assertEqual(args[:at] + args[at + 1:], base["serve_args"][:at] + base["serve_args"][at + 1:])
        self.assertNotEqual(base["serve_args"][at], "direct")  # the base is not changed
        for options, message in (({"--no-such-flag": "1"}, "do not pass once"),
                                 ({"--enable-prefix-caching": "1"}, "do not pass once"),
                                 ({"--load-format": 1}, "values are strings")):
            with self.subTest(options=options), self.assertRaisesRegex(SystemExit, message):
                recipe.overlay({"extends": {}, "serve_options": options}, base)

    def test_r6m_changes_only_its_own_settings_over_r6l(self):
        spark = load_spark()
        r6l = load("experiments/2026-10-14-r6l/r6l-release.json")
        r6m = spark.read_cluster("experiments/2026-10-14-r6m/r6m-release.json")
        self.assertEqual({k for k in set(r6l["environment"]) | set(r6m["environment"])
                          if r6l["environment"].get(k) != r6m["environment"].get(k)},
                         {"SPARKNET_ROCE_KERNELS", "SPARKNET_ROCE_SPIN_LIMIT", "SPARKNET_ROCE_TIMEOUT_MS",
                          "SPARK3_ENGRAM_ASYNC"})
        self.assertEqual(r6m["serve_args"], r6l["serve_args"])
        self.assertEqual({k: v for k, v in r6m.items() if k not in ("container", "environment", "upstreams_config", "notes")},
                         {k: v for k, v in r6l.items() if k not in ("container", "environment", "upstreams_config", "notes")})
        # An arm of the recipe names its shape: it must not follow the site's cabling.
        unpinned = {"extends": {"config": "config/cluster.json"}, "set": {}}
        read = spark.read_json
        with mock.patch.object(spark, "read_json", lambda path: unpinned if path == "arm.json" else read(path)), \
                self.assertRaisesRegex(SystemExit, "name its shape"):
            spark.read_cluster("arm.json")


class GLPTest(unittest.TestCase):
    """``glp`` renders the steered model name, vLLM's steering variables and the file's mount."""

    CANDIDATE = "experiments/2026-10-28-glp-dual-serving/cluster.json"
    STEERED = "deepseek-v4.1-flash-weightless"

    def resolved(self, change=None) -> dict:
        candidate = load(self.CANDIDATE)
        if change:
            change(candidate)
        return recipe.resolve(candidate, "tp4-ring")

    def test_the_block_renders_the_name_variables_and_mount(self):
        cluster = self.resolved()
        args = cluster["serve_args"]
        at = args.index("--served-model-name")
        self.assertEqual(args[at + 1 : at + 4], ["deepseek-v4.1-flash", self.STEERED, "--host"])
        self.assertEqual(cluster["environment"]["WEIGHTLESS_STEER_PATH"], "/glp/vector.gguf")
        self.assertEqual(cluster["environment"]["WEIGHTLESS_STEER_MODEL"], self.STEERED)
        self.assertIn([recipe.glp_file(cluster), "/glp/vector.gguf", "ro"], cluster["container"]["mounts"])
        self.assertEqual(
            recipe.glp_file(cluster),
            "{home}/.cache/huggingface/hub/models--msuiche--DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-39-L1-39-a0.75"
            "/snapshots/2715ffd51f59899115853e1118db080536966c44/glp.deepseek-v41-flash-1017-GLP-39-L1-39-a0.75.gguf")
        self.assertEqual(
            recipe.glp_download(cluster),
            "hf download msuiche/DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-39-L1-39-a0.75 "
            "glp.deepseek-v41-flash-1017-GLP-39-L1-39-a0.75.gguf --revision 2715ffd51f59899115853e1118db080536966c44")

    def test_a_recipe_without_the_block_serves_one_name(self):
        cluster = recipe.resolve(load(FIXTURE), "tp4-ring")
        self.assertIsNone(recipe.glp_file(cluster))
        self.assertNotIn("WEIGHTLESS_STEER_PATH", cluster["environment"])
        self.assertNotIn("/glp/vector.gguf", [mount[1] for mount in cluster["container"]["mounts"]])

    def test_steering_written_by_hand_beside_the_block_is_refused(self):
        def by_hand(candidate):
            candidate["environment"]["WEIGHTLESS_STEER_PATH"] = "/glp/vector.gguf"
        with self.assertRaisesRegex(SystemExit, "does not set them itself"):
            self.resolved(by_hand)

    def test_an_incomplete_block_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "glp lacks sha256"):
            self.resolved(lambda candidate: candidate["glp"].pop("sha256"))

    def test_an_arm_renames_unsets_or_keeps_the_steering(self):
        base = self.resolved()
        renamed = recipe.overlay({"extends": {}, "set": {"glp": {"served_model_name": "other"}}}, base)
        names = renamed["serve_args"][renamed["serve_args"].index("--served-model-name") + 1:][:2]
        self.assertEqual(names, ["deepseek-v4.1-flash", "other"])
        self.assertEqual(renamed["environment"]["WEIGHTLESS_STEER_MODEL"], "other")
        self.assertEqual([m[1] for m in renamed["container"]["mounts"]].count("/glp/vector.gguf"), 1)
        off = recipe.overlay({"extends": {}, "unset": ["glp"]}, base)
        self.assertNotIn(self.STEERED, off["serve_args"])
        self.assertNotIn("WEIGHTLESS_STEER_MODEL", off["environment"])
        self.assertNotIn("WEIGHTLESS_STEER_PATH", off["environment"])
        self.assertNotIn("/glp/vector.gguf", [mount[1] for mount in off["container"]["mounts"]])
        mounts = recipe.overlay({"extends": {}, "set": {"container": {"mounts": [["/x", "/cache", "rw"]]}}}, base)
        self.assertIn([recipe.glp_file(base), "/glp/vector.gguf", "ro"], mounts["container"]["mounts"])
        self.assertEqual(recipe.overlay({"extends": {}}, base)["serve_args"], base["serve_args"])

    def test_a_switched_arm_over_a_ring_base_strips_ring_controls(self):
        base = self.resolved()
        arm = {
            "extends": {},
            "set": {"fabric": {"transport": "oneshot-switched", "topology": "switched"}},
        }
        switched = recipe.overlay(arm, base)
        for key in ("NCCL_ALGO", "NCCL_MIN_NCHANNELS", "NCCL_MIN_TRAFFIC_PER_CHANNEL",
                    "NCCL_THREAD_THRESHOLDS", "NCCL_SWITCHLESS_BIDIRECTIONAL"):
            self.assertNotIn(key, switched["environment"])
        for key, value in recipe.SWITCHED_DIRECT_ENV.items():
            self.assertEqual(switched["environment"][key], value, key)
        explicit = recipe.overlay({**arm, "unset": ["benchmark_reference", "environment.NCCL_ALGO"]}, base)
        self.assertNotIn("NCCL_ALGO", explicit["environment"])
        self.assertNotIn("benchmark_reference", explicit)

    def test_glp27_spec_v3_overlay_arms_resolve(self):
        spark = load_spark()
        for arm in (
            "experiments/2026-10-31-glp-specv3-fold-steering/glp27-tp4.json",
            "experiments/2026-10-31-glp-specv3-fold-steering/glp27-tp3.json",
        ):
            cluster = spark.read_cluster(arm)
            self.assertEqual(
                cluster["glp"]["repo"],
                "msuiche/DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-27-L11-37-a3.5",
            )
            self.assertEqual(
                cluster["glp"]["revision"],
                "4d570926e9dd4fa7247d126072c34e249c89abd7",
            )
            self.assertEqual(
                cluster["glp"]["file"],
                "glp.deepseek-v41-flash-1017-GLP-27-L11-37-a3.5.gguf",
            )
            self.assertEqual(
                cluster["glp"]["sha256"],
                "24e97d41a9a4f77adad78ff4cb888cb4e339eb62151dbf37a7fcd3ea30eb442e",
            )
            self.assertEqual(cluster["environment"]["WEIGHTLESS_STEER_PATH"], "/glp/vector.gguf")


class TypedFeaturesRecipeTest(unittest.TestCase):
    """Typed cluster feature sections validate and render into --additional-config."""

    CANDIDATE_82 = "experiments/2026-10-26-spark-ds41f-candidate/candidate-82/cluster.json"

    def _additional(self, cluster: dict) -> dict:
        return json.loads(argument(cluster, "--additional-config"))

    def test_typed_recipe_resolves_and_merges_across_shapes(self):
        c82 = load(self.CANDIDATE_82)

        tp4 = recipe.resolve(c82, "tp4-ring")
        add_tp4 = self._additional(tp4)
        self.assertEqual(add_tp4["ced"], {"replay_window": 128, "prefix_extend": False})
        self.assertEqual(
            add_tp4["scheduler"],
            {"idle_burst_coalesce_ms": 20, "idle_burst_quiet_ms": 0.4, "late_admission_layer": 30},
        )
        self.assertEqual(
            add_tp4["l2_prefetch"],
            {"enabled": True, "wo_mb": 15, "ffn_mb": 12, "next_mb": 12, "grid": 2, "wo_bands": "17-32=10"},
        )
        self.assertIs(add_tp4["display_carveout_weights"], False)
        self.assertEqual(add_tp4["dead_rows_tau"], 0.2)
        self.assertNotIn("dead_rows_tau", json.loads(argument(tp4, "--speculative-config")))
        self.assertNotIn("expert_offload", add_tp4)

        tp2_direct = recipe.resolve(c82, "tp2-direct")
        tp2_switched = recipe.resolve(c82, "tp2-switched")
        self.assertEqual(self._additional(tp2_direct)["expert_offload"]["global_slots"], 10120)
        self.assertEqual(self._additional(tp2_switched)["expert_offload"]["global_slots"], 9600)
        self.assertEqual(self._additional(tp2_switched)["expert_offload"]["slots"], 240)
        self.assertEqual(self._additional(tp2_switched)["dead_rows_tau"], 0.3)

        tp1 = recipe.resolve(c82, "tp1")
        self.assertEqual(self._additional(tp1)["expert_offload"]["offload_dspark"], True)
        self.assertEqual(self._additional(tp1)["expert_offload"]["dspark_slots"], 96)
        self.assertEqual(self._additional(tp1)["dead_rows_tau"], 0.45)

        pp2 = recipe.resolve(c82, "pp2-tp2-ring")
        add_pp2 = self._additional(pp2)
        self.assertEqual(add_pp2["scheduler"], {"idle_burst_coalesce_ms": 20, "idle_burst_quiet_ms": 0.4})
        self.assertEqual(add_pp2["pipeline_parallel"], {"sparknet_p2p": True})
        self.assertNotIn("dead_rows_tau", add_pp2)

    def test_pp_shape_or_overlay_strips_late_admission_unless_explicit(self):
        c82 = load(self.CANDIDATE_82)
        explicit_pp = json.loads(json.dumps(c82))
        explicit_pp["shapes"]["pp2-tp2-ring"]["scheduler"] = {"late_admission_layer": 18}
        resolved_pp = recipe.resolve(explicit_pp, "pp2-tp2-ring")
        self.assertEqual(self._additional(resolved_pp)["scheduler"]["late_admission_layer"], 18)

        tp4 = recipe.resolve(c82, "tp4-ring")
        pp_overlay = recipe.overlay(
            {"extends": {}, "set": {"pipeline_parallel_size": 2, "nodes": 4}},
            tp4,
        )
        self.assertNotIn("late_admission_layer", self._additional(pp_overlay)["scheduler"])

        pp_overlay_explicit = recipe.overlay(
            {
                "extends": {},
                "set": {
                    "pipeline_parallel_size": 2,
                    "nodes": 4,
                    "scheduler": {"late_admission_layer": 22},
                },
            },
            tp4,
        )
        self.assertEqual(self._additional(pp_overlay_explicit)["scheduler"]["late_admission_layer"], 22)

    def test_overlay_and_unset_update_additional_config_cleanly(self):
        c82 = load(self.CANDIDATE_82)
        tp2 = recipe.resolve(c82, "tp2-direct")

        updated = recipe.overlay(
            {
                "extends": {},
                "set": {
                    "ced": {"replay_window": 256, "prefix_extend": True},
                    "host": {"roce_aux_efficiency_cores": True, "display_carveout_weights": False},
                    "l2_prefetch": False,
                    "expert_offload": False,
                    "speculative": {"dead_rows_tau": 0.35},
                },
            },
            tp2,
        )
        add_updated = self._additional(updated)
        self.assertEqual(add_updated["ced"], {"replay_window": 256, "prefix_extend": True})
        self.assertEqual(add_updated["l2_prefetch"], {"enabled": False})
        self.assertNotIn("expert_offload", add_updated)
        self.assertIs(add_updated["roce_aux_efficiency_cores"], True)
        self.assertIs(add_updated["display_carveout_weights"], False)
        self.assertEqual(add_updated["dead_rows_tau"], 0.35)
        self.assertNotIn("dead_rows_tau", json.loads(argument(updated, "--speculative-config")))

        cleared_tau = recipe.overlay({"extends": {}, "set": {"speculative": {"dead_rows_tau": 0.0}}}, updated)
        self.assertNotIn("dead_rows_tau", self._additional(cleared_tau))

        no_spec = recipe.overlay({"extends": {}, "set": {"speculative": False}}, tp2)
        self.assertNotIn("--speculative-config", no_spec["serve_args"])
        self.assertNotIn("dead_rows_tau", self._additional(no_spec))

        stripped_all = recipe.overlay(
            {
                "extends": {},
                "set": {"speculative": {"dead_rows_tau": None}},
                "unset": [
                    "ced",
                    "scheduler",
                    "l2_prefetch",
                    "expert_offload",
                    "host.display_carveout_weights",
                ],
            },
            tp2,
        )
        self.assertNotIn("--additional-config", stripped_all["serve_args"])

    def test_sink_secondary_gate_renders_and_clears(self):
        base = recipe.resolve(load(self.CANDIDATE_82), "tp4-ring")
        with_secondary = recipe.overlay(
            {
                "extends": {},
                "set": {
                    "sink": {
                        "enabled": True,
                        "threshold": 70000.0,
                        "low_threshold": 40000.0,
                        "bos_cos_threshold": 0.7,
                    }
                },
            },
            base,
        )
        self.assertEqual(
            self._additional(with_secondary)["sink"],
            {
                "enabled": True,
                "threshold": 70000.0,
                "low_threshold": 40000.0,
                "bos_cos_threshold": 0.7,
            },
        )
        cleared = recipe.overlay(
            {
                "extends": {},
                "unset": ["sink.low_threshold", "sink.bos_cos_threshold"],
            },
            with_secondary,
        )
        self.assertNotIn("low_threshold", self._additional(cleared)["sink"])
        self.assertNotIn("bos_cos_threshold", self._additional(cleared)["sink"])

    def test_typed_feature_validation_and_legacy_env_conflicts(self):
        base = recipe.resolve(load(self.CANDIDATE_82), "tp4-ring")
        invalid_overlays = (
            {"ced": "bad"},
            {"ced": {"replay_window": 64}},
            {"ced": {"replay_window": True}},
            {"ced": {"prefix_extend": "true"}},
            {"ced": {"unknown": 1}},
            {"scheduler": {"idle_burst_coalesce_ms": -1}},
            {"scheduler": {"idle_burst_quiet_ms": True}},
            {"scheduler": {"late_admission_layer": -1}},
            {"scheduler": {"late_admission_layer": False}},
            {"scheduler": {"extra": 1}},
            {"l2_prefetch": "yes"},
            {"l2_prefetch": {"enabled": 1}},
            {"l2_prefetch": {"wo_mb": 0}},
            {"l2_prefetch": {"grid": 0}},
            {"l2_prefetch": {"wo_bands": ""}},
            {"l2_prefetch": {"extra": 1}},
            {"expert_offload": True},
            {"expert_offload": {"slots": -1}},
            {"expert_offload": {"static_slots": -2}},
            {"expert_offload": {"lookahead_topk": 0}},
            {"expert_offload": {"lru_window_frac": 0.0}},
            {"expert_offload": {"lru_window_frac": 1.5}},
            {"expert_offload": {"half_life": 0}},
            {"expert_offload": {"cache_dir": ""}},
            {"expert_offload": {"extra": 1}},
            {"pipeline_parallel": {"sparknet_p2p": 1}},
            {"pipeline_parallel": {"extra": True}},
            {"sink": "bad"},
            {"sink": False},
            {"sink": {"unknown": 1}},
            {"sink": {"enabled": 1}},
            {"sink": {"rejection": "true"}},
            {"sink": {"column": -1}},
            {"sink": {"column": True}},
            {"sink": {"threshold": 0}},
            {"sink": {"threshold": -0.5}},
            {"sink": {"threshold": True}},
            {"sink": {"max_retries": -1}},
            {"sink": {"max_retries": False}},
            {"sink": {"enabled": False, "rejection": True}},
            {"sink": {"low_threshold": 0, "bos_cos_threshold": 0.7}},
            {"sink": {"low_threshold": 40000}},
            {"sink": {"bos_cos_threshold": 0.7}},
            {"sink": {"low_threshold": 40000, "bos_cos_threshold": 0.0}},
            {"sink": {"low_threshold": 40000, "bos_cos_threshold": 1.1}},
            {"sink": {"threshold": 70000, "low_threshold": 70000, "bos_cos_threshold": 0.7}},
            {"sink": {"threshold": 70000, "low_threshold": 80000, "bos_cos_threshold": 0.7}},
            {"host": {"display_carveout_weights": "0"}},
            {"host": {"roce_aux_efficiency_cores": 1}},
            {"speculative": {"dead_rows_tau": -0.1}},
            {"speculative": {"dead_rows_tau": True}},
            {"environment": {"VLLM_DS41_CED_REPLAY_WINDOW": "256"}},
            {"environment": {"VLLM_IDLE_BURST_COALESCE_MS": "20"}},
            {"environment": {"VLLM_DS41_L2_PREFETCH_WO_MB": "15"}},
            {"environment": {"SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS": "0"}},
            {"environment": {"SPARK_DS41F_DSPARK_DEAD_ROWS_TAU": "0.2"}},
        )
        for bad_set in invalid_overlays:
            with self.subTest(bad_set=bad_set), self.assertRaises(SystemExit):
                recipe.overlay({"extends": {}, "set": bad_set}, base)

    def test_site_file_allows_and_validates_typed_ced(self):
        settings = {"ced": {"replay_window": 256, "prefix_extend": True}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / recipe.SITE_FILE).write_text(json.dumps({"shape": "tp4-ring", "set": settings}))
            self.assertEqual(recipe.site_settings(root), settings)

        c82_tp4 = recipe.resolve(load(self.CANDIDATE_82), "tp4-ring")
        sited = recipe.with_site_settings(c82_tp4, settings)
        self.assertEqual(sited["ced"], settings["ced"])
        self.assertEqual(self._additional(sited)["ced"], settings["ced"])
        self.assertEqual(self._additional(sited)["dead_rows_tau"], 0.2)

        bad_sites = (
            {"ced": {"replay_window": "256"}},
            {"ced": {"replay_window": 64}},
            {"ced": {"replay_window": True}},
            {"ced": {"prefix_extend": "true"}},
            {"ced": {"unknown": 1}},
            {"ced": {"replay_window": 256}, "environment": {"VLLM_DS41_CED_REPLAY_WINDOW": "256"}},
        )
        for bad in bad_sites:
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "config").mkdir()
                (root / recipe.SITE_FILE).write_text(json.dumps({"shape": "tp4-ring", "set": bad}))
                with self.assertRaises(SystemExit):
                    recipe.site_settings(root)

    def test_sink_resolves_across_shapes_overrides_and_rejects_legacy_env(self):
        c82 = json.loads(json.dumps(load(self.CANDIDATE_82)))
        c82["sink"] = {"enabled": False}

        for shape in ("tp4-ring", "tp3-triangle", "tp1", "pp2-tp2-ring"):
            with self.subTest(shape=shape):
                resolved = recipe.resolve(c82, shape)
                raw_add = argument(resolved, "--additional-config")
                self.assertIn('"sink":{"enabled":false}', raw_add)
                self.assertEqual(self._additional(resolved)["sink"], {"enabled": False})

        with_shape_override = json.loads(json.dumps(c82))
        with_shape_override["shapes"]["tp3-triangle"]["sink"] = {
            "enabled": True,
            "rejection": True,
            "column": 4,
            "threshold": 0.35,
            "low_threshold": 0.2,
            "bos_cos_threshold": 0.75,
            "max_retries": 2,
        }
        with_shape_override["shapes"]["tp1"]["sink"] = None
        tp4_default = recipe.resolve(with_shape_override, "tp4-ring")
        tp3_overridden = recipe.resolve(with_shape_override, "tp3-triangle")
        tp1_unset = recipe.resolve(with_shape_override, "tp1")
        self.assertEqual(self._additional(tp4_default)["sink"], {"enabled": False})
        self.assertEqual(
            self._additional(tp3_overridden)["sink"],
            {
                "enabled": True,
                "rejection": True,
                "column": 4,
                "threshold": 0.35,
                "low_threshold": 0.2,
                "bos_cos_threshold": 0.75,
                "max_retries": 2,
            },
        )
        self.assertNotIn("sink", self._additional(tp1_unset))

        arm_override = recipe.overlay(
            {"extends": {}, "set": {"sink": {"enabled": True, "max_retries": 2}}},
            tp4_default,
        )
        self.assertEqual(self._additional(arm_override)["sink"], {"enabled": True, "max_retries": 2})

        arm_unset = recipe.overlay({"extends": {}, "set": {"sink": None}}, arm_override)
        self.assertNotIn("sink", self._additional(arm_unset))

        for env_key in (
            "VLLM_SINK_REJECTION",
            "VLLM_SINK_DETECTOR_COLUMN",
            "VLLM_SINK_DETECTOR_THRESHOLD",
            "VLLM_SINK_REJECTION_MAX_RETRIES",
        ):
            with self.subTest(env_key=env_key), self.assertRaisesRegex(
                SystemExit, "typed feature config conflicts with legacy environment variables"
            ):
                recipe.overlay(
                    {"extends": {}, "set": {"environment": {env_key: "0"}}},
                    tp4_default,
                )

        bad_recipe = json.loads(json.dumps(c82))
        bad_recipe["environment"]["VLLM_SINK_REJECTION"] = "0"
        with self.assertRaisesRegex(
            SystemExit, "typed feature config conflicts with legacy environment variables: VLLM_SINK_REJECTION"
        ):
            recipe.resolve(bad_recipe, "tp4-ring")


class OverlayValidationAndDraftsTest(unittest.TestCase):
    def test_overlay_set_drafts_updates_speculative_and_capture_ladder(self):
        base = recipe.resolve(load("config/cluster.json"), "tp4-switched")
        arm = recipe.overlay({"extends": {}, "set": {"drafts": 7}}, base)
        self.assertNotIn("drafts", arm)
        args = arm["serve_args"]
        spec = json.loads(args[args.index("--speculative-config") + 1])
        comp = json.loads(args[args.index("--compilation-config") + 1])
        streams = int(args[args.index("--max-num-seqs") + 1])
        batched = int(args[args.index("--max-num-batched-tokens") + 1])
        expected_rows = streams * (1 + 7)
        self.assertEqual(spec["num_speculative_tokens"], 7)
        self.assertEqual(int(args[args.index("--max-cudagraph-capture-size") + 1]), expected_rows)
        self.assertEqual(comp["cudagraph_capture_sizes"], recipe.capture_sizes(expected_rows))
        self.assertEqual(int(args[args.index("--long-prefill-token-threshold") + 1]), batched - expected_rows)
        self.assertEqual(recipe.capture_problems(arm), ([], []))

    def test_overlay_set_drafts_zero_strips_speculative_and_shrinks_capture(self):
        base = recipe.resolve(load("config/cluster.json"), "tp4-switched")
        arm = recipe.overlay({"extends": {}, "set": {"drafts": 0}}, base)
        args = arm["serve_args"]
        streams = int(args[args.index("--max-num-seqs") + 1])
        self.assertNotIn("--speculative-config", args)
        self.assertEqual(int(args[args.index("--max-cudagraph-capture-size") + 1]), streams)
        self.assertEqual(recipe.capture_problems(arm), ([], []))

    def test_overlay_set_drafts_respects_explicit_serve_options_and_rejects_conflicts(self):
        base = recipe.resolve(load("config/cluster.json"), "tp4-switched")
        arm = recipe.overlay(
            {
                "extends": {},
                "set": {"drafts": 7},
                "serve_options": {"--long-prefill-token-threshold": "4096"},
            },
            base,
        )
        args = arm["serve_args"]
        self.assertEqual(args[args.index("--long-prefill-token-threshold") + 1], "4096")
        for bad_set in (
            {"drafts": -1},
            {"drafts": True},
            {"drafts": "7"},
            {"drafts": 7, "speculative": False},
            {"drafts": 7, "speculative": {"num_speculative_tokens": 5}},
        ):
            with self.assertRaises(SystemExit, msg=f"expected refusal for {bad_set!r}"):
                recipe.overlay({"extends": {}, "set": bad_set}, base)

    def test_overlay_set_sizing_renders_flags_and_rejects_unknown_keys(self):
        base = recipe.resolve(load("config/cluster.json"), "tp4-switched")
        arm = recipe.overlay(
            {"extends": {}, "set": {"sizing": {"max_num_seqs": 8, "max_num_batched_tokens": 12288}}},
            base,
        )
        self.assertNotIn("sizing", arm)
        args = arm["serve_args"]
        drafts = json.loads(args[args.index("--speculative-config") + 1])["num_speculative_tokens"]
        expected_rows = 8 * (1 + drafts)
        self.assertEqual(args[args.index("--max-num-seqs") + 1], "8")
        self.assertEqual(args[args.index("--max-num-batched-tokens") + 1], "12288")
        self.assertEqual(int(args[args.index("--max-cudagraph-capture-size") + 1]), expected_rows)
        self.assertEqual(int(args[args.index("--long-prefill-token-threshold") + 1]), 12288 - expected_rows)
        self.assertEqual(recipe.capture_problems(arm), ([], []))
        with self.assertRaises(SystemExit):
            recipe.overlay({"extends": {}, "set": {"sizing": {"bogus_key": 1}}}, base)

    def test_overlay_set_fails_closed_on_unknown_keys(self):
        base = recipe.resolve(load("config/cluster.json"), "tp4-switched")
        for bad_key in ("env", "cudagraph_mode", "shapes", "default_shape", "unknown_knob"):
            with self.assertRaises(SystemExit, msg=f"expected refusal for set.{bad_key}") as ctx:
                recipe.overlay({"extends": {}, "set": {bad_key: {}}}, base)
            if bad_key == "env":
                self.assertIn("environment", str(ctx.exception))

    def test_tilelang_prefill_r10_arms_render_dynamic_seven_drafts(self):
        spark = load_spark()
        for rel, expected_drafts in (
            ("experiments/2026-12-18-tilelang-prefill/tp4-switched.json", 5),
            ("experiments/2026-12-18-tilelang-prefill/tp4.json", 5),
            ("experiments/2026-12-18-tilelang-prefill/tp4-d7.json", 7),
        ):
            arm = spark.read_cluster(rel)
            args = arm["serve_args"]
            spec = json.loads(args[args.index("--speculative-config") + 1])
            self.assertEqual(spec["num_speculative_tokens"], expected_drafts)
            self.assertNotIn("drafts", arm)
            self.assertEqual(recipe.capture_problems(arm), ([], []))

    def test_kv_offload_renders_transfer_config_and_fails_closed(self):
        promoted = recipe.resolve(load("config/cluster.json"), "tp4-ring")
        self.assertIn("--kv-transfer-config", promoted["serve_args"])
        base = recipe.overlay({"extends": {}, "set": {"kv_offload": False}}, promoted)
        self.assertNotIn("--kv-transfer-config", base["serve_args"])

        # Enable via overlay with defaults.
        arm = recipe.overlay(
            {"extends": {}, "set": {"kv_offload": {"enabled": True, "backend": "spark_nvme"}}},
            base,
        )
        args = arm["serve_args"]
        self.assertIn("--kv-transfer-config", args)
        kv_cfg = json.loads(args[args.index("--kv-transfer-config") + 1])
        self.assertEqual(kv_cfg["kv_connector"], "SparkNVMeKVConnector")
        self.assertEqual(kv_cfg["kv_connector_module_path"], "spark_ds41.kv_offload.connector")
        self.assertEqual(kv_cfg["kv_role"], "kv_both")
        self.assertEqual(kv_cfg["kv_load_failure_policy"], "recompute")
        self.assertEqual(
            kv_cfg["kv_connector_extra_config"],
            {
                "min_offload_tokens": 4096,
                "nvme_capacity_gb": 64,
                "nvme_ring_dir": "/cache/ds41_kv_nvme",
                "spec_module_path": "spark_ds41.kv_offload.spec",
                "spec_name": "SparkNVMeOffloadingSpec",
            },
        )

        # Override capacity / QD / eviction / expert-IO deferral via chained overlay.
        arm2 = recipe.overlay(
            {
                "extends": {},
                "set": {
                    "kv_offload": {
                        "capacity_gb": 32,
                        "write_qd": 2,
                        "read_qd": 32,
                        "eviction_policy": "leaf_first",
                        "defer_stores_during_expert_io": True,
                    }
                },
            },
            arm,
        )
        kv_cfg2 = json.loads(arm2["serve_args"][arm2["serve_args"].index("--kv-transfer-config") + 1])
        self.assertEqual(kv_cfg2["kv_connector_extra_config"]["nvme_capacity_gb"], 32)
        self.assertEqual(kv_cfg2["kv_connector_extra_config"]["nvme_write_qd"], 2)
        self.assertEqual(kv_cfg2["kv_connector_extra_config"]["nvme_read_qd"], 32)
        self.assertEqual(kv_cfg2["kv_connector_extra_config"]["nvme_eviction_policy"], "leaf_first")
        self.assertIs(kv_cfg2["kv_connector_extra_config"]["nvme_defer_stores_during_expert_io"], True)

        # Disabling via false / null / enabled=false removes --kv-transfer-config cleanly.
        for disable in (False, None, {"enabled": False}):
            off = recipe.overlay({"extends": {}, "set": {"kv_offload": disable}}, arm)
            self.assertNotIn("--kv-transfer-config", off["serve_args"])

        # Fail-closed on unsupported keys or bad values.
        for bad in (
            {"backend": "cpu"},
            {"capacity_gb": 0},
            {"min_offload_tokens": -1},
            {"failure_policy": "ignore"},
            {"eviction_policy": "fifo"},
            {"defer_stores_during_expert_io": "true"},
            {"bogus": 1},
            True,
        ):
            with self.assertRaises(SystemExit, msg=f"expected refusal for kv_offload={bad!r}"):
                recipe.overlay({"extends": {}, "set": {"kv_offload": bad}}, base)


class LiteRecipeTest(unittest.TestCase):
    """``lite`` renders the co-served fast model selector and typed --additional-config."""

    GLP_CANDIDATE = "experiments/2026-10-28-glp-dual-serving/cluster.json"
    LITE_NAME = "deepseek-v4.1-flash-lite"
    STEERED_NAME = "deepseek-v4.1-flash-weightless"

    def _served_names(self, cluster: dict) -> list[str]:
        args = cluster["serve_args"]
        start = args.index("--served-model-name") + 1
        end = start
        while end < len(args) and not args[end].startswith("--"):
            end += 1
        return args[start:end]

    def _additional(self, cluster: dict) -> dict:
        if "--additional-config" not in cluster["serve_args"]:
            return {}
        return json.loads(argument(cluster, "--additional-config"))

    def test_lite_true_and_typed_overlay_render_beside_stock_and_glp(self):
        base = recipe.resolve(load(self.GLP_CANDIDATE), "tp4-ring")
        self.assertEqual(self._served_names(base), ["deepseek-v4.1-flash", self.STEERED_NAME])
        self.assertNotIn("lite", self._additional(base))

        enabled = recipe.overlay({"extends": {}, "set": {"lite": True}}, base)
        self.assertEqual(
            self._served_names(enabled),
            ["deepseek-v4.1-flash", self.STEERED_NAME, self.LITE_NAME],
        )
        self.assertEqual(
            self._additional(enabled)["lite"],
            {
                "enabled": True,
                "served_model_name": self.LITE_NAME,
                "reasoning_effort": "low",
                "thinking_token_budget": 512,
                "generation_defaults": {"temperature": 0.0},
                "moe": True,
                "relax_acceptance": True,
                "dead_rows_tau": True,
                "gcouple_scale": True,
            },
        )

        # Speculative drafter quantization is configurable and stripped from --speculative-config.
        dq_off = recipe.overlay(
            {"extends": {}, "set": {"speculative": {"draft_quantization": False}}},
            enabled,
        )
        self.assertIs(self._additional(dq_off)["draft_quantization"], False)
        self.assertNotIn(
            "draft_quantization",
            json.loads(argument(dq_off, "--speculative-config")),
        )
        dq_obj = recipe.overlay(
            {
                "extends": {},
                "set": {
                    "speculative": {
                        "draft_quantization": {
                            "enabled": True,
                            "lm_head": "mxfp4",
                            "markov_head": "mxfp8",
                        }
                    }
                },
            },
            dq_off,
        )
        self.assertIs(self._additional(dq_obj)["draft_quantization"], True)

        # Stripping optional GLP keeps stock + lite intact without touching lite config.
        no_glp = recipe.without_glp(enabled)
        self.assertEqual(self._served_names(no_glp), ["deepseek-v4.1-flash", self.LITE_NAME])
        self.assertEqual(self._additional(no_glp)["lite"], self._additional(enabled)["lite"])

        # Customizing fields and clearing optional budget/tau preserves remaining defaults.
        tuned = recipe.overlay(
            {
                "extends": {},
                "set": {
                    "lite": {
                        "served_model_name": "ds41-fast",
                        "reasoning_effort": "none",
                        "thinking_token_budget": None,
                        "speculative": {
                            "relax_top_k": 2,
                            "dead_rows_tau": None,
                            "gcouple_scale": None,
                        },
                        "moe": {"anchor_top_k": 5, "draft_top_k": 4},
                    }
                },
            },
            enabled,
        )
        self.assertEqual(
            self._served_names(tuned),
            ["deepseek-v4.1-flash", self.STEERED_NAME, "ds41-fast"],
        )
        tuned_lite = self._additional(tuned)["lite"]
        self.assertEqual(tuned_lite["served_model_name"], "ds41-fast")
        self.assertEqual(tuned_lite["reasoning_effort"], "none")
        self.assertNotIn("thinking_token_budget", tuned_lite)
        self.assertEqual(tuned_lite["speculative"]["relax_top_k"], 2)
        self.assertNotIn("dead_rows_tau", tuned_lite["speculative"])
        self.assertNotIn("gcouple_scale", tuned_lite["speculative"])
        self.assertEqual(tuned_lite["moe"]["anchor_top_k"], 5)
        self.assertEqual(tuned_lite["moe"]["draft_top_k"], 4)

        # Disabling via false, null, enabled=false, unset, or without_lite removes all served/runtime traces.
        for disabled, drops_key in (
            (recipe.overlay({"extends": {}, "set": {"lite": False}}, tuned), False),
            (recipe.overlay({"extends": {}, "set": {"lite": None}}, tuned), False),
            (recipe.overlay({"extends": {}, "set": {"lite": {"enabled": False}}}, tuned), False),
            (recipe.overlay({"extends": {}, "unset": ["lite"]}, tuned), True),
            (recipe.without_lite(tuned), True),
        ):
            if drops_key:
                self.assertNotIn("lite", disabled)
            self.assertEqual(self._served_names(disabled), ["deepseek-v4.1-flash", self.STEERED_NAME])
            self.assertNotIn("lite", self._additional(disabled))

    def test_lite_resolves_per_shape_and_rejects_invalid_configs_and_legacy_env(self):
        raw = json.loads(json.dumps(load("config/cluster.json")))
        raw["glp"] = load(self.GLP_CANDIDATE)["glp"]
        raw["lite"] = True
        raw["shapes"]["tp3-triangle"]["lite"] = {
            "reasoning_effort": "none",
            "thinking_token_budget": 256,
            "moe": {"anchor_top_k": 5, "draft_top_k": 3},
        }
        raw["shapes"]["tp1"]["lite"] = False

        tp4 = recipe.resolve(raw, "tp4-ring")
        tp3 = recipe.resolve(raw, "tp3-triangle")
        tp1 = recipe.resolve(raw, "tp1")

        self.assertIn(self.LITE_NAME, self._served_names(tp4))
        self.assertEqual(self._additional(tp4)["lite"]["reasoning_effort"], "low")
        self.assertEqual(self._additional(tp3)["lite"]["reasoning_effort"], "none")
        self.assertEqual(self._additional(tp3)["lite"]["thinking_token_budget"], 256)
        self.assertEqual(self._additional(tp3)["lite"]["moe"]["anchor_top_k"], 5)
        self.assertNotIn(self.LITE_NAME, self._served_names(tp1))
        self.assertNotIn("lite", self._additional(tp1))

        invalid_sets = (
            {"lite": "fast"},
            {"lite": 1},
            {"lite": {"unknown": 1}},
            {"lite": {"enabled": 1}},
            {"lite": {"served_model_name": ""}},
            {"lite": {"served_model_name": "--bad"}},
            {"lite": {"served_model_name": "deepseek-v4.1-flash"}},
            {"lite": {"served_model_name": self.STEERED_NAME}},
            {"lite": {"reasoning_effort": "extreme"}},
            {"lite": {"thinking_token_budget": 8}},
            {"lite": {"thinking_token_budget": True}},
            {"lite": {"generation_defaults": {"temperature": -0.1}}},
            {"lite": {"generation_defaults": {"top_p": 0.0}}},
            {"lite": {"generation_defaults": {"top_k": -2}}},
            {"lite": {"generation_defaults": {"unknown": 1}}},
            {"lite": {"speculative": {"relax_top_k": 1}}},
            {"lite": {"speculative": {"relax_top_k": 17}}},
            {"lite": {"speculative": {"relax_max_gap": -0.1}}},
            {"lite": {"speculative": {"relax_max_gap": 0.2, "think_relax_max_gap": 0.5}}},
            {"lite": {"speculative": {"anti_repeat_window": 4096}}},
            {"lite": {"speculative": {"dead_rows_tau": -0.1}}},
            {"lite": {"speculative": {"gcouple_scale": -0.1}}},
            {"lite": {"speculative": {"gcouple_scale": 2.5}}},
            {"lite": {"speculative": {"cert_sampled": True}}},
            {"lite": {"speculative": {"cert_max_rows": 16}}},
            {"lite": {"speculative": {"unknown": 1}}},
            {"lite": {"speculative": False, "relax_acceptance": True}},
            {"lite": {"relax_acceptance": False, "speculative": {"relax_acceptance": True}}},
            {"speculative": {"draft_quantization": "bad"}},
            {"speculative": {"draft_quantization": {"lm_head": "fp8"}}},
            {"speculative": {"draft_quantization": {"markov_head": "fp4"}}},
            {"speculative": {"draft_quantization": {"unknown": 1}}},
            {"lite": {"moe": {"anchor_top_k": 0}}},
            {"lite": {"moe": {"anchor_top_k": 7}}},
            {"lite": {"moe": {"anchor_top_k": 3, "draft_top_k": 4}}},
            {"lite": {"moe": {"min_top_k": 4, "draft_top_k": 3, "anchor_top_k": 4}}},
            {"lite": {"moe": {"min_weight_share": 0.8}}},
            {"lite": {"moe": {"preserve_first_layers": 21, "preserve_last_layers": 20}}},
            {"lite": {"moe": {"unknown": 1}}},
            {"environment": {"VLLM_DS41_LITE": "1"}},
            {"environment": {"VLLM_DS41_LITE_MODEL": "fast"}},
            {"environment": {"SPARK_DS41F_LITE": "1"}},
            {"environment": {"SPARK_DS41F_LITE_MODEL": "fast"}},
            {"environment": {"SPARK_DS41F_GCOUPLE": "0.8"}},
            {"environment": {"SPARK_DS41F_CERT_SAMPLED": "1"}},
            {"environment": {"SPARK_DS41F_CERT_MAX_ROWS": "16"}},
        )
        for bad_set in invalid_sets:
            with self.subTest(bad_set=bad_set), self.assertRaises(SystemExit):
                recipe.overlay({"extends": {}, "set": bad_set}, tp4)

        # Site settings must not accept model-selector blocks.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / recipe.SITE_FILE).write_text(
                json.dumps({"shape": "tp4-ring", "set": {"lite": True}})
            )
            with self.assertRaises(SystemExit):
                recipe.site_settings(root)

    def test_doctor_validates_lite_consistency_and_candidate_profiles(self):
        spark = load_spark()
        for rel in (
            "experiments/2026-12-20-lite-model-selector/tp4.json",
            "experiments/2026-12-20-lite-model-selector/tp4-switched.json",
            "experiments/2026-12-20-lite-model-selector/tp3-triangle.json",
            "experiments/2026-12-20-lite-model-selector/tp3.json",
            "experiments/2026-12-20-lite-model-selector/tp1.json",
        ):
            with self.subTest(profile=rel):
                cluster = spark.read_cluster(rel)
                self.assertIn(self.LITE_NAME, self._served_names(cluster))
                self.assertEqual(spark.lite_problems(cluster), [])

        tampered = json.loads(
            json.dumps(spark.read_cluster("experiments/2026-12-20-lite-model-selector/tp4.json"))
        )
        tampered["serve_args"].remove(self.LITE_NAME)
        self.assertTrue(any("served_model_name" in p for p in spark.lite_problems(tampered)))


class UltraAndLoRARecipeTest(unittest.TestCase):
    REV = "51d564197d509291d07c404eba56d9143664ee7b"
    SHA = "7ba2fd567fc7762c1901c3928c497668542931a15713c1f4b2b6ed0a77693b1a1"[:64]
    TINYERC2_SHA = "7ba2fd567fc7762c1901c3928c497668542931a5713c1f4b2b6ed0a77693b1a1"
    GLP_BLOCK = {
        "served_model_name": "deepseek-v4.1-flash-weightless",
        "repo": "example-org/ds41-glp",
        "revision": "a" * 40,
        "file": "vector.gguf",
        "sha256": "c" * 64,
    }

    @staticmethod
    def _served_names(cluster: dict) -> list[str]:
        args = cluster["serve_args"]
        start = args.index("--served-model-name") + 1
        end = start
        while end < len(args) and not args[end].startswith("--"):
            end += 1
        return args[start:end]

    def test_ultra_preset_in_recipe_shape_and_overlay(self):
        base_recipe = load("config/cluster.json")
        self.assertIs(base_recipe["ultra"], True)
        base_recipe.pop("glp", None)
        base_recipe.pop("lite", None)
        resolved = recipe.resolve(base_recipe, "tp4-ring")
        self.assertNotIn("ultra", resolved)
        self.assertEqual(resolved["lora"], recipe.DEFAULT_ULTRA_LORA)
        self.assertEqual(resolved["lora"]["repo"], "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2")
        self.assertEqual(resolved["lora"]["revision"], self.REV)
        self.assertEqual(resolved["lora"]["sha256"], self.TINYERC2_SHA)
        self.assertEqual(
            self._served_names(resolved),
            ["deepseek-v4.1-flash", "deepseek-v4.1-flash-ultra"],
        )
        self.assertEqual(
            resolved["environment"][recipe.LORA_DIR],
            f"/lora/models--JordiHugging--DeepSeek-V4.1-Flash-1214-TinyERC2/snapshots/{self.REV}",
        )
        self.assertEqual(resolved["environment"][recipe.LORA_MODEL], "deepseek-v4.1-flash-ultra")
        self.assertNotIn(recipe.LORA_GEN_DEFAULTS, resolved["environment"])
        self.assertIn(
            [
                "{home}/.cache/huggingface/hub",
                "/lora",
                "ro",
            ],
            resolved["container"]["mounts"],
        )

        # Per-shape override can disable or customize ultra.
        per_shape = load("config/cluster.json")
        per_shape.pop("glp", None)
        per_shape.pop("lite", None)
        per_shape["ultra"] = True
        per_shape["shapes"]["tp1"]["ultra"] = False
        per_shape["shapes"]["tp3-triangle"]["ultra"] = {
            "generation_defaults": {"temperature": 0.7, "top_p": 0.95}
        }
        tp1 = recipe.resolve(per_shape, "tp1")
        self.assertNotIn("lora", tp1)
        self.assertEqual(self._served_names(tp1), ["deepseek-v4.1-flash"])
        tp3 = recipe.resolve(per_shape, "tp3-triangle")
        self.assertEqual(
            json.loads(tp3["environment"][recipe.LORA_GEN_DEFAULTS]),
            {"temperature": 0.7, "top_p": 0.95},
        )

        # Overlay preset customization: local path drops default repo/revision/sha256,
        # and new repo/revision drops TinyERC2's sha256 unless explicitly pinned.
        local_ultra = recipe.overlay(
            {"extends": {}, "set": {"ultra": {"path": "{home}/adapters/custom"}}},
            tp1,
        )
        self.assertEqual(
            local_ultra["lora"],
            {"served_model_name": "deepseek-v4.1-flash-ultra", "path": "{home}/adapters/custom"},
        )
        other_rev = "b" * 40
        other_hf = recipe.overlay(
            {"extends": {}, "set": {"ultra": {"revision": other_rev}}},
            tp1,
        )
        self.assertEqual(other_hf["lora"]["revision"], other_rev)
        self.assertNotIn("sha256", other_hf["lora"])

        # Disabling via ultra: false, ultra: null, ultra.enabled: false, or unset: ["ultra"].
        for disabler in (
            {"extends": {}, "set": {"ultra": False}},
            {"extends": {}, "set": {"ultra": None}},
            {"extends": {}, "set": {"ultra": {"enabled": False}}},
            {"extends": {}, "unset": ["ultra"]},
        ):
            with self.subTest(disabler=disabler):
                cleared = recipe.overlay(disabler, resolved)
                self.assertNotIn("lora", cleared)
                self.assertEqual(self._served_names(cleared), ["deepseek-v4.1-flash"])
                self.assertNotIn(recipe.LORA_DIR, cleared["environment"])
                self.assertNotIn(recipe.LORA_MODEL, cleared["environment"])
                self.assertNotIn("/lora", [m[1] for m in cleared["container"]["mounts"]])

    def test_four_endpoint_isolation_and_independent_stripping(self):
        rec = load("config/cluster.json")
        rec["glp"] = self.GLP_BLOCK
        rec["lite"] = True
        rec["ultra"] = True
        four = recipe.resolve(rec, "tp4-ring")
        expected_four = [
            "deepseek-v4.1-flash",
            "deepseek-v4.1-flash-weightless",
            "deepseek-v4.1-flash-lite",
            "deepseek-v4.1-flash-ultra",
        ]
        self.assertEqual(self._served_names(four), expected_four)

        # Replacing container.mounts in a child overlay preserves model, /glp/vector.gguf, and /lora mounts
        # and keeps canonical --served-model-name ordering.
        remounted = recipe.overlay(
            {"extends": {}, "set": {"container": {"mounts": [["{checkout}/cache", "/cache", "rw"]]}}},
            four,
        )
        self.assertEqual(self._served_names(remounted), expected_four)
        mount_targets = [m[1] for m in remounted["container"]["mounts"]]
        self.assertIn(recipe.GLP_TARGET, mount_targets)
        self.assertIn(recipe.LORA_TARGET, mount_targets)

        no_glp = recipe.without_glp(four)
        self.assertEqual(
            self._served_names(no_glp),
            ["deepseek-v4.1-flash", "deepseek-v4.1-flash-lite", "deepseek-v4.1-flash-ultra"],
        )
        no_lite = recipe.without_lite(four)
        self.assertEqual(
            self._served_names(no_lite),
            ["deepseek-v4.1-flash", "deepseek-v4.1-flash-weightless", "deepseek-v4.1-flash-ultra"],
        )
        no_lora = recipe.without_lora(four)
        self.assertEqual(
            self._served_names(no_lora),
            ["deepseek-v4.1-flash", "deepseek-v4.1-flash-weightless", "deepseek-v4.1-flash-lite"],
        )

    def test_ultra_rejects_conflicts_collisions_handwritten_env_and_bad_fields(self):
        rec = load("config/cluster.json")
        rec["glp"] = self.GLP_BLOCK
        rec["lite"] = True
        rec.pop("ultra", None)
        base = recipe.resolve(rec, "tp4-ring")

        # Cannot set both ultra and lora in the same block.
        both = load("config/cluster.json")
        both["ultra"] = True
        both["lora"] = {"served_model_name": "x", "path": "/a"}
        with self.assertRaisesRegex(SystemExit, "both ultra and lora"):
            recipe.resolve(both, "tp4-ring")
        with self.assertRaisesRegex(SystemExit, "both ultra and lora"):
            recipe.overlay(
                {"extends": {}, "set": {"ultra": True, "lora": {"served_model_name": "x", "path": "/a"}}},
                base,
            )

        # Handwritten LoRA env vars or /lora mount rejected.
        for key in (recipe.LORA_DIR, recipe.LORA_MODEL, recipe.LORA_GEN_DEFAULTS):
            with self.subTest(env=key), self.assertRaisesRegex(SystemExit, "does not set them itself"):
                recipe.overlay({"extends": {}, "set": {"environment": {key: "/lora"}}}, base)
        with self.assertRaisesRegex(SystemExit, "does not set them itself"):
            recipe.overlay(
                {"extends": {}, "set": {"container": {"mounts": [["/host/a", "/lora", "ro"]]}}},
                base,
            )

        # Collisions with stock, glp, or lite names rejected.
        for colliding in (
            "deepseek-v4.1-flash",
            "deepseek-v4.1-flash-weightless",
            "deepseek-v4.1-flash-lite",
        ):
            with self.subTest(colliding=colliding), self.assertRaisesRegex(SystemExit, "collides"):
                recipe.overlay(
                    {"extends": {}, "set": {"ultra": {"served_model_name": colliding}}},
                    base,
                )

        bad_sets = (
            {"ultra": "yes"},
            {"ultra": {"enabled": "true"}},
            {"ultra": {"unknown_key": 1}},
            {"lora": {"served_model_name": "", "path": "/a"}},
            {"lora": {"served_model_name": "--bad", "path": "/a"}},
            {"lora": {"served_model_name": "has space", "path": "/a"}},
            {"lora": {"served_model_name": "a"}},
            {"lora": {"served_model_name": "a", "path": "/a", "repo": "o/r", "revision": self.REV}},
            {"lora": {"served_model_name": "a", "repo": "no-slash", "revision": self.REV}},
            {"lora": {"served_model_name": "a", "repo": "o/r", "revision": "short"}},
            {"lora": {"served_model_name": "a", "path": "/a", "sha256": "short"}},
            {"lora": {"served_model_name": "a", "path": "/a", "sha256": "Z" * 64}},
            {"lora": {"served_model_name": "a", "path": "/a", "generation_defaults": {"temperature": -0.1}}},
            {"lora": {"served_model_name": "a", "path": "/a", "generation_defaults": {"top_p": 1.5}}},
            {"lora": {"served_model_name": "a", "path": "/a", "generation_defaults": {"min_p": -0.1}}},
            {"lora": {"served_model_name": "a", "path": "/a", "generation_defaults": {"bad_key": 1}}},
        )
        for bad_set in bad_sets:
            with self.subTest(bad_set=bad_set), self.assertRaises(SystemExit):
                recipe.overlay({"extends": {}, "set": bad_set}, base)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / recipe.SITE_FILE).write_text(
                json.dumps({"shape": "tp4-ring", "set": {"ultra": True}})
            )
            with self.assertRaises(SystemExit):
                recipe.site_settings(root)

    def test_ultra_candidate_profiles_resolve_and_pass_doctor_checks(self):
        spark = load_spark()
        for rel in (
            "experiments/2026-12-20-ultra-model-selector/tp4.json",
            "experiments/2026-12-20-ultra-model-selector/tp4-switched.json",
            "experiments/2026-12-20-ultra-model-selector/tp3-triangle.json",
            "experiments/2026-12-20-ultra-model-selector/tp3.json",
            "experiments/2026-12-20-ultra-model-selector/tp2-direct.json",
            "experiments/2026-12-20-ultra-model-selector/tp1.json",
        ):
            with self.subTest(profile=rel):
                cluster = spark.read_cluster(rel)
                self.assertEqual(
                    self._served_names(cluster),
                    [
                        "deepseek-v4.1-flash",
                        "deepseek-v4.1-flash-weightless",
                        "deepseek-v4.1-flash-lite",
                        "deepseek-v4.1-flash-ultra",
                    ],
                )
                self.assertEqual(spark.lite_problems(cluster), [])
                self.assertEqual(spark.lora_problems(cluster), [])

    def test_multi_loras_five_endpoints_and_partial_degradation(self):
        spark = load_spark()
        rec = load("config/cluster.json")
        rec["glp"] = self.GLP_BLOCK
        rec["lite"] = True
        rec["ultra"] = True
        base = recipe.resolve(rec, "tp4-ring")

        five = recipe.overlay(
            {
                "extends": {},
                "set": {
                    "loras": [
                        {
                            "served_model_name": "deepseek-v4.1-flash-ultra",
                            "path": "{home}/deepseek-cache/lora/TinyERC2",
                            "sha256": "a" * 64,
                        },
                        {
                            "served_model_name": "deepseek-v4.1-flash-uncensored",
                            "path": "{home}/deepseek-cache/lora/ds41f-1214-uncensored",
                            "generation_defaults": {"temperature": 0.9},
                        },
                    ]
                },
            },
            base,
        )
        self.assertNotIn("lora", five)
        self.assertEqual(
            self._served_names(five),
            [
                "deepseek-v4.1-flash",
                "deepseek-v4.1-flash-weightless",
                "deepseek-v4.1-flash-lite",
                "deepseek-v4.1-flash-ultra",
                "deepseek-v4.1-flash-uncensored",
            ],
        )
        self.assertEqual(spark.lora_problems(five), [])
        env_parsed = json.loads(five["environment"][recipe.LORAS_ENV])
        self.assertEqual(
            env_parsed,
            [
                {"model": "deepseek-v4.1-flash-ultra", "dir": "/lora/0"},
                {
                    "model": "deepseek-v4.1-flash-uncensored",
                    "dir": "/lora/1",
                    "generation_defaults": {"temperature": 0.9},
                },
            ],
        )
        self.assertIn(["{home}/deepseek-cache/lora/TinyERC2", "/lora/0", "ro"], five["container"]["mounts"])
        self.assertIn(
            ["{home}/deepseek-cache/lora/ds41f-1214-uncensored", "/lora/1", "ro"],
            five["container"]["mounts"],
        )

        # Partial drop removes only the missing adapter and keeps the rest cleanly.
        only_uncens = recipe.without_lora(five, drop_names={"deepseek-v4.1-flash-ultra"})
        self.assertEqual(
            self._served_names(only_uncens),
            [
                "deepseek-v4.1-flash",
                "deepseek-v4.1-flash-weightless",
                "deepseek-v4.1-flash-lite",
                "deepseek-v4.1-flash-uncensored",
            ],
        )
        self.assertEqual(spark.lora_problems(only_uncens), [])

        # Full drop removes all LoRA env vars, mounts, and aliases.
        no_loras = recipe.without_lora(five)
        self.assertNotIn(recipe.LORAS_ENV, no_loras["environment"])
        self.assertEqual(
            self._served_names(no_loras),
            [
                "deepseek-v4.1-flash",
                "deepseek-v4.1-flash-weightless",
                "deepseek-v4.1-flash-lite",
            ],
        )
        self.assertEqual(spark.lora_problems(no_loras), [])

    def test_multi_loras_mount_identity_top_k_shape_inheritance_and_series(self):
        spark = load_spark()
        rec = load("config/cluster.json")
        rec["glp"] = self.GLP_BLOCK
        rec["lite"] = True
        rec["ultra"] = True
        base = recipe.resolve(rec, "tp4-ring")

        five = recipe.overlay(
            {
                "extends": {},
                "set": {
                    "loras": [
                        {
                            "served_model_name": "deepseek-v4.1-flash-ultra",
                            "path": "{home}/deepseek-cache/lora/TinyERC2",
                        },
                        {
                            "served_model_name": "deepseek-v4.1-flash-uncensored",
                            "path": "{home}/deepseek-cache/lora/ds41f-1214-uncensored",
                            "generation_defaults": {"temperature": 0.9, "top_k": 40},
                        },
                    ]
                },
            },
            base,
        )
        self.assertEqual(spark.lora_problems(five), [])

        # F3: Swapped host sources, rw mount, missing mount, and unexpected /lora/2 mount are rejected.
        swapped = json.loads(json.dumps(five))
        for m in swapped["container"]["mounts"]:
            if m[1] == "/lora/0":
                m[0] = "{home}/deepseek-cache/lora/ds41f-1214-uncensored"
            elif m[1] == "/lora/1":
                m[0] = "{home}/deepseek-cache/lora/TinyERC2"
        self.assertTrue(any("/lora/0" in p for p in spark.lora_problems(swapped)))

        writable = json.loads(json.dumps(five))
        for m in writable["container"]["mounts"]:
            if m[1] == "/lora/1":
                m[2] = "rw"
        self.assertTrue(any("expected" in p or "mount" in p for p in spark.lora_problems(writable)))

        missing_mount = json.loads(json.dumps(five))
        missing_mount["container"]["mounts"] = [
            m for m in missing_mount["container"]["mounts"] if m[1] != "/lora/1"
        ]
        self.assertTrue(any("/lora/1" in p for p in spark.lora_problems(missing_mount)))

        extra_mount = json.loads(json.dumps(five))
        extra_mount["container"]["mounts"].append(["{home}/extra", "/lora/2", "ro"])
        self.assertTrue(any("/lora/2" in p for p in spark.lora_problems(extra_mount)))

        dot_mount = json.loads(json.dumps(five))
        for m in dot_mount["container"]["mounts"]:
            if m[1] == "/lora/0":
                m[1] = "/lora/./0"
        self.assertTrue(any("canonical" in p for p in spark.lora_problems(dot_mount)))

        four_elem = json.loads(json.dumps(five))
        for m in four_elem["container"]["mounts"]:
            if m[1] == "/lora/0":
                m.append("z")
        self.assertTrue(any("3 elements" in p for p in spark.lora_problems(four_elem)))

        for bad_args in (
            ["-v", "/tmp/evil:/lora/0:ro"],
            ["--mount=type=bind,src=/tmp/evil,dst=/lora/1,readonly"],
        ):
            with self.subTest(bad_args=bad_args):
                injected_arg = json.loads(json.dumps(five))
                injected_arg["container"]["docker_run_args"] = list(
                    injected_arg["container"].get("docker_run_args", [])
                ) + bad_args
                self.assertTrue(
                    any("docker_run_args" in p for p in spark.lora_problems(injected_arg))
                )

        # Ambiguous concrete profile (single lora + loras=[]) and single-lora env injection rejected.
        ambig = json.loads(json.dumps(base))
        ambig["loras"] = []
        self.assertTrue(any("both lora and loras" in p for p in spark.lora_problems(ambig)))
        self.assertEqual(len(recipe.lora_mounts(ambig)), 1)

        single_injected_env = json.loads(json.dumps(base))
        single_injected_env["environment"][recipe.LORAS_ENV] = "[]"
        self.assertTrue(any(recipe.LORAS_ENV in p for p in spark.lora_problems(single_injected_env)))

        single_bad_gen = json.loads(json.dumps(base))
        single_bad_gen["environment"][recipe.LORA_GEN_DEFAULTS] = '{"temperature":0.1}'
        self.assertTrue(
            any(recipe.LORA_GEN_DEFAULTS in p for p in spark.lora_problems(single_bad_gen))
        )

        # F5: Host validation rejects invalid top_k matching runtime rules (int >= -1).
        for bad_top_k in (-2, 3.5, True, "40"):
            with self.subTest(bad_top_k=bad_top_k), self.assertRaises(SystemExit):
                recipe.overlay(
                    {
                        "extends": {},
                        "set": {
                            "lora": {
                                "served_model_name": "deepseek-v4.1-flash-uncensored",
                                "path": "{home}/a",
                                "generation_defaults": {"top_k": bad_top_k},
                            }
                        },
                    },
                    base,
                )
        ok_top_k = recipe.overlay(
            {
                "extends": {},
                "set": {
                    "lora": {
                        "served_model_name": "deepseek-v4.1-flash-uncensored",
                        "path": "{home}/a",
                        "generation_defaults": {"top_k": -1},
                    }
                },
            },
            base,
        )
        self.assertEqual(spark.lora_problems(ok_top_k), [])

        # F8: Child shape inheriting from a shape with ultra/lora cleanly overrides with loras.
        raw_shapes = load("config/cluster.json")
        raw_shapes["ultra"] = True
        raw_shapes["shapes"]["tp4-multi"] = {
            "extends": "tp4-ring",
            "loras": [
                {"served_model_name": "deepseek-v4.1-flash-ultra", "path": "{home}/u"},
                {"served_model_name": "deepseek-v4.1-flash-uncensored", "path": "{home}/b"},
            ],
        }
        multi_shape = recipe.resolve(raw_shapes, "tp4-multi")
        self.assertNotIn("lora", multi_shape)
        self.assertEqual(len(multi_shape["loras"]), 2)
        self.assertEqual(spark.lora_problems(multi_shape), [])

        # F1: Experimental multi-LoRA lock, manifest, series, and tp4.json overlay are fully build-ready.
        ml_lock = load("experiments/2026-12-22-multi-lora/upstreams.lock.json")
        ml_manifest = load("experiments/2026-12-22-multi-lora/source-manifest.json")
        self.assertEqual(ml_lock["generated_from_baseline"], "2026-12-21-spark-ds41f-1221")
        vllm_src = ml_lock["sources"]["vllm"]
        series_entries = spark.read_series(ROOT / vllm_src["patch_series"])
        self.assertEqual(len(series_entries), 45)
        self.assertEqual(
            series_entries[-1],
            "0045-Support-multiple-LoRA-aliases-and-per-adapter-KV-salts.patch",
        )
        self.assertEqual(vllm_src["patch_count"], 45)
        self.assertEqual(spark.patchset_sha256(vllm_src), vllm_src["patchset_sha256"])
        self.assertEqual(spark.source_identifier_problems(ml_lock, ml_manifest), [])
        bi = spark.build_inputs(ml_lock)
        self.assertEqual(bi["vllm"]["expected_tree"], vllm_src["expected_tree"])
        ml_tp4 = spark.read_cluster("experiments/2026-12-22-multi-lora/tp4.json")
        self.assertEqual(spark.lora_problems(ml_tp4), [])
        self.assertEqual(spark.arm_note_problems(ml_tp4, ml_lock, ml_manifest), [])


if __name__ == "__main__":
    unittest.main()

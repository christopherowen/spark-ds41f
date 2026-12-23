"""Each release's frozen recipe is what it qualified, and production is the newest release.

A promotion adds ``releases/<name>/`` (the recipe and its lock, never edited afterwards) and a
baseline manifest naming them, the arm each shape qualified on, and any change made to the
recipe after the release. No test names a release: these checks read the manifests."""

import html
import json
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import recipe  # noqa: E402
import render_docs  # noqa: E402
from test_recipe import RENDERED, REPORTING_ARGS, host_mounts, load_spark  # noqa: E402

# What names a configuration rather than what it serves.
NAMING = ("promoted_baseline", "upstreams_config", "benchmark_reference", "shape", "notes")


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def releases() -> dict[str, dict]:
    """The baseline manifests that freeze their recipe, by manifest name."""
    out = {}
    for path in sorted((ROOT / "manifests/baselines").glob("*.json")):
        manifest = json.loads(path.read_text())
        if "recipe" in manifest:
            out[path.stem] = manifest
    return out


def serving(cluster: dict) -> dict:
    out = {k: v for k, v in host_mounts(cluster).items() if k not in NAMING}
    out["environment"] = {k: v for k, v in out["environment"].items() if k not in RENDERED}
    return out


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.releases = releases()
        self.spark = load_spark()

    def test_each_release_is_its_qualified_arms(self):
        """At each shape it qualified, a release's recipe resolves to the arm it was measured
        on, apart from the names, the fabric settings sparknet renders from the node map, the
        release tag of the same image, and the changes its manifest records after release."""
        self.assertTrue(self.releases)
        for name, manifest in self.releases.items():
            frozen = load(manifest["recipe"])
            self.assertEqual(frozen["promoted_baseline"], name)
            self.assertEqual(frozen["container"]["image"], manifest["image_tag"], name)
            self.assertTrue(manifest["qualified_arms"], name)
            for shape, arm_path in manifest["qualified_arms"].items():
                with self.subTest(release=name, shape=shape):
                    arm = self.spark.read_cluster(arm_path)
                    if arm["container"]["image"] != manifest["image_tag"]:
                        self.assertEqual(arm["container"]["image"], manifest["build"]["built_as"])
                        arm["container"]["image"] = manifest["image_tag"]
                    for change in manifest.get("changed_after_release", []):
                        self.assertTrue(change["why"])
                        if shape in change["shapes"]:
                            arm = recipe.overlay({"extends": {}, **change["overlay"]}, arm)
                    self.assertEqual(serving(recipe.resolve(frozen, shape)), serving(arm))

    def test_each_release_is_frozen_with_its_lock(self):
        for name, manifest in self.releases.items():
            directory = Path(manifest["recipe"]).parent
            frozen = load(manifest["recipe"])
            self.assertEqual(frozen["upstreams_config"], f"{directory}/upstreams.lock.json", name)
            self.assertEqual(load(frozen["upstreams_config"])["generated_from_baseline"], name)
            references = {entry.get("benchmark_reference") for entry in frozen["shapes"].values()}
            self.assertIn(manifest["benchmark_reference"], references, name)

    def test_production_is_the_newest_release(self):
        """The newest release's copies plus explicitly recorded image-admission and reporting defaults."""
        production = load("config/cluster.json")
        manifest = self.releases[production["promoted_baseline"]]
        self.assertEqual(max(self.releases, key=lambda n: self.releases[n]["captured_at"]),
                         production["promoted_baseline"])
        frozen = load(manifest["recipe"])
        for path in sorted((ROOT / "manifests/runtime-defaults").glob("*.json")):
            change = json.loads(path.read_text())
            self.assertIn(change["baseline"], self.releases)
            self.assertTrue(change["reason"])
            self.assertTrue(change["qualification"])
            self.assertTrue(change.get("serve_options") or change.get("serve_flags_added")
                            or change.get("site_fields") or change.get("environment_added"))
            if change["baseline"] != production["promoted_baseline"]:
                continue
            for flag, values in change.get("serve_options", {}).items():
                # Defaults may change admission limits or reporting flags, never
                # silently replace a released model, image, source lock or numerical setting.
                self.assertEqual(flag, "--limit-mm-per-prompt")
                self.assertEqual(set(json.loads(values["after"])), {"image"})
                count = json.loads(values["after"])["image"]
                self.assertIs(type(count), int)
                self.assertGreaterEqual(count, 0)
                index = frozen["serve_args"].index(flag) + 1
                self.assertEqual(frozen["serve_args"][index], values["before"])
                frozen["serve_args"][index] = values["after"]
            for field, values in change.get("site_fields", {}).items():
                # Where a site keeps its files, never what the release serves.
                self.assertEqual(field, "host.home")
                self.assertEqual(frozen["host"]["home"], values["before"])
                frozen["host"]["home"] = values["after"]
            for key, value in change.get("environment_added", {}).items():
                # Image-admission byte budgets added alongside --limit-mm-per-prompt.
                self.assertEqual(key, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES")
                self.assertIsInstance(value, str)
                self.assertRegex(value, r"^[1-9][0-9]*$")
                self.assertNotIn(key, frozen["environment"])
                frozen["environment"][key] = value
            for entry in change.get("serve_flags_added", []):
                flag = entry["flag"]
                self.assertIn(flag, REPORTING_ARGS)
                self.assertNotIn(flag, frozen["serve_args"])
                after_index = frozen["serve_args"].index(entry["after"])
                frozen["serve_args"].insert(after_index + 1, flag)
        self.assertEqual({k: v for k, v in production.items() if k != "upstreams_config"},
                         {k: v for k, v in frozen.items() if k != "upstreams_config"})
        self.assertNotIn("upstreams_config", production)
        self.assertEqual(load("upstreams.lock.json"), load(frozen["upstreams_config"]))

    def test_each_release_follows_the_one_it_names(self):
        for name, manifest in self.releases.items():
            previous = manifest.get("previous_baseline")
            if previous in self.releases:
                self.assertLess(self.releases[previous]["captured_at"], manifest["captured_at"], name)

    def test_generated_docs_and_pages_match_manifests(self):
        """README.md, docs/current-state.md, TODO.md, and docs/index.html stay in sync with
        config/cluster.json, upstreams.lock.json, and manifests/."""
        self.assertEqual(render_docs.main(["--check"]), 0)

        data = render_docs.collect_manifest_data()
        production = load("config/cluster.json")
        upstreams_lock = load("upstreams.lock.json")
        self.assertEqual(data["promoted_baseline"], production["promoted_baseline"])
        self.assertEqual(
            [u["patch_count"] for u in data["upstreams"] if u["name"] == "vllm"],
            [upstreams_lock["sources"]["vllm"]["patch_count"]],
        )
        self.assertEqual(
            [s["name"] for s in data["shapes"]],
            list(production["shapes"].keys()),
        )
        for s in data["shapes"]:
            if s["benchmark_reference"]:
                steady_guard = float(s.get("steady_memguard_gib", 3.0))
                self.assertIsNotNone(s["memory"], s["name"])
                self.assertGreater(s["memory"]["head_min_available_gib"], steady_guard + 1.0, s["name"])
                self.assertGreater(s["memory"]["worker_min_available_gib"], steady_guard + 1.0, s["name"])
                self.assertGreater(s["memory"]["headroom_above_steady_guard_gib"], 1.0, s["name"])
                self.assertEqual(s["memory"]["max_swap_growth_gib"], 0.0, s["name"])
            else:
                self.assertIsNone(s["memory"], s["name"])
        # A pipeline-parallel shape says so, and its reference run is filed under it, not under
        # the tensor-parallel shape that has the same Sparks and fabric.
        for s in data["shapes"]:
            self.assertEqual(s["pipeline_parallel_size"], 2 if s["name"].startswith("pp2-") else 1, s["name"])
        by_path = {b["path"]: b for b in data["benchmarks"]}
        for s in data["shapes"]:
            if s["pipeline_parallel_size"] > 1 and s["benchmark_reference"]:
                self.assertEqual(by_path[s["benchmark_reference"]]["shape"], s["name"])
                self.assertEqual(by_path[s["benchmark_reference"]]["release"], s["qualified_release"])
        suite_dirs = sorted(
            p.name
            for p in (ROOT / "manifests/suites").iterdir()
            if p.is_dir() and not p.name.endswith(("-single-stream", "-sampled", "-c32"))
        )
        self.assertEqual([s["id"] for s in data["suites"]], suite_dirs)

        with tempfile.TemporaryDirectory() as tmp:
            site_dir = Path(tmp) / "site"
            self.assertEqual(render_docs.main(["--site-dir", str(site_dir)]), 0)
            self.assertTrue((site_dir / "index.html").is_file())
            self.assertTrue((site_dir / ".nojekyll").is_file())
            self.assertTrue((site_dir / "data.json").is_file())
            site_data = json.loads((site_dir / "data.json").read_text())
            self.assertEqual(site_data["promoted_baseline"], production["promoted_baseline"])
            # Every shape the page can select has its own address: its own link-preview card, then
            # on to the page with the shape selected. A later variant of a layout has none.
            linked = [s["name"] for s in render_docs.site_link_shapes(data)]
            self.assertIn(production["default_shape"], linked)
            self.assertNotIn("tp3-triangle-4k", linked)
            self.assertEqual(
                sorted(p.parent.name for p in site_dir.glob("*/index.html")),
                sorted(linked + ["love"]),
            )
            # The community page is one card per post in site/love.json, newest first, each a link to
            # the post holding its author, text, date and pictures; the pictures are addresses on X's
            # picture host, never files here. The home page's carousel is the newest post of each
            # author, newest first, without pictures, turned by love.js.
            love_page = (site_dir / "love" / "index.html").read_text()
            home_page = (site_dir / "index.html").read_text()
            posts = render_docs.love_posts()
            self.assertGreaterEqual(len({post["url"].split("/")[3].lower() for post in posts}), render_docs.SITE_LOVE_FEATURED)
            ids = [int(post["url"].rsplit("/", 1)[1]) for post in posts]
            self.assertEqual(ids, sorted(ids, reverse=True))
            self.assertEqual(re.findall(r'<a class="love-card" [^>]*data-post="(\d+)"', love_page), [str(i) for i in ids])
            self.assertNotIn("__", love_page)
            self.assertNotIn("__LOVE", home_page)
            self.assertEqual(love_page, (ROOT / "docs/love/index.html").read_text())
            self.assertEqual((site_dir / "love.js").read_text(), (ROOT / "site/love.js").read_text())
            self.assertFalse((site_dir / "love" / "posts.json").exists())
            self.assertEqual(home_page.count('<a class="love-card" '), render_docs.SITE_LOVE_FEATURED)
            featured, authors = [], set()
            for post in posts:
                author = post["url"].split("/")[3].lower()
                if author not in authors and len(featured) < render_docs.SITE_LOVE_FEATURED:
                    featured.append(post["url"])
                authors.add(author)
            self.assertEqual(
                re.findall(r'<a class="love-card" href="([^"]+)"', home_page),
                featured,
            )
            for post in posts:
                link = f'<a class="love-card" href="{post["url"]}" rel="noopener"'
                self.assertEqual(love_page.count(link), 1, post["url"])
                for picture in post.get("media", []):
                    self.assertIn(html.escape(picture, quote=True), love_page)
                    self.assertNotIn(html.escape(picture, quote=True), home_page)
            for page in (love_page, home_page):
                self.assertEqual(set(re.findall(r'<img src="(https://[^/"]+/)', page)), {"https://pbs.twimg.com/"})
                self.assertNotIn("platform.twitter.com", page)
            self.assertEqual(render_docs.love_date({"url": "https://x.com/m7jazin/status/2132584915002621971"}).isoformat(), "2026-12-14")
            # What an author typed between backticks is code, between double asterisks bold; the rest is escaped.
            self.assertEqual(
                render_docs._love_text("a `b <c>` **d** `**e**`\n<f> & `g"),
                "a <code>b &lt;c&gt;</code> <strong>d</strong> <code>**e**</code><br>&lt;f&gt; &amp; `g",
            )
            self.assertIn("<code>spark-ds41f</code>", love_page)
            # Relative addresses, so the pages work at switchle.ss and under a project path alike.
            self.assertNotIn('love.js"', love_page)
            # Its link-preview image is its own card view (?card), photographed by scripts/render-og.
            card = re.findall(r'content="(https://switchle\.ss/[^"]*\.png[^"]*)"', love_page)
            self.assertEqual(len(card), 2)
            self.assertRegex(card[0], r"^https://switchle\.ss/love/og\.png\?v=[0-9a-f]{10}$")
            self.assertEqual(card[0], card[1])
            self.assertIn('<div class="og-h">tokens<br>are <em>love</em></div>', love_page)
            for name in ("og.png", "heart.png"):
                self.assertEqual((site_dir / "love" / name).read_bytes(), (ROOT / "docs/love" / name).read_bytes())
            # The image is 1800x945, as the page declares, and well under a megabyte.
            image = (ROOT / "docs/love/og.png").read_bytes()
            self.assertEqual(struct.unpack(">II", image[16:24]), (1800, 945))
            self.assertIn('<meta property="og:image:width" content="1800">', love_page)
            self.assertIn('<meta property="og:image:height" content="945">', love_page)
            self.assertLess(len(image), 900_000)
            self.assertIn('<script src="love.js" defer></script>', home_page)
            self.assertIn('href="love/"', home_page)
            for name in linked:
                shape_page = (site_dir / name / "index.html").read_text()
                self.assertNotIn("__", shape_page, name)
                self.assertIn(f'<meta property="og:url" content="https://switchle.ss/{name}/">', shape_page)
                self.assertRegex(
                    shape_page,
                    rf'<meta name="twitter:image" content="https://switchle\.ss/og/{name}\.png\?v=[0-9a-f]{{10}}">',
                )
                self.assertIn(f'location.replace("../?shape={name}" + location.hash)', shape_page)
                # A crawler that followed a refresh would read the page's card, not the shape's.
                self.assertNotIn("http-equiv", shape_page)
            html_text = (site_dir / "index.html").read_text()
            self.assertNotIn("__SPARK_RANGE__", html_text)
            self.assertIn("one to eight DGX Sparks", html_text)
            match = re.search(
                r'<script id="manifest-data" type="application/json">\s*(.*?)\s*</script>',
                html_text,
                re.S,
            )
            self.assertIsNotNone(match)
            embedded = json.loads(match.group(1))
            self.assertEqual(embedded["promoted_baseline"], production["promoted_baseline"])
            self.assertEqual(len(embedded["suites"]), len(suite_dirs))
            self.assertIn("benchmarks", embedded)
            bench_by_path = {b["path"]: b for b in embedded["benchmarks"]}
            suite_by_path = {s["path"]: s for s in embedded["suites"]}
            suite_by_id = {s["id"]: s for s in embedded["suites"]}
            for s in embedded["shapes"]:
                ref = s.get("benchmark_reference")
                if not ref:
                    continue
                if ref.endswith(".json"):
                    self.assertIn(ref, bench_by_path, s["name"])
                rec = (
                    suite_by_path.get(ref)
                    or suite_by_id.get(f"{embedded['promoted_baseline']}-{s['name']}")
                    or bench_by_path.get(ref)
                )
                self.assertIsNotNone(rec, f"missing site benchmark/suite for {s['name']}")
                self.assertIn("c1", rec["runs"], s["name"])
                self.assertTrue(rec["prefill"], f"missing prefill points for {s['name']}")


if __name__ == "__main__":
    unittest.main()

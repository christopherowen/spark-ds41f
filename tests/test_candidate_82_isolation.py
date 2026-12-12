"""Run release diagnostics only from their dedicated candidate overlays."""
import io
import json
from pathlib import Path
import runpy
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spark_ds41f.config import read_cluster

CANDIDATE = ROOT / "experiments/2026-10-26-spark-ds41f-candidate/candidate-82"
PROBES = ROOT / "experiments/2026-12-12-c82-r14"
R16 = ROOT / "experiments/2026-12-12-c82-r16"
CONTROLS = {
    "SPARK_DS41F_R14_CONTROL", "SPARK_DEAD_ARM", "VLLM_SERVER_DEV_MODE",
    "SPARK_DS41F_R16_PROBE_HASH",
    "VLLM_DS41_LOOP_CED_REPLAY_WINDOW",
}
MODULES = ("spark_arithmetic_probe", "spark_dead_probe", "spark_wo_probe",
           "model_watch", "sitecustomize", "spark_prefill_trace", "spark_register_index",
           "spark_projection_check")


class ReleaseIsolation(unittest.TestCase):
    def test_dead_row_traces_require_every_step_on_every_rank(self):
        compare = runpy.run_path(str(
            ROOT / "experiments/2026-12-12-dead-row-bisect/compare.py"
        ))["compare"]

        def rank(i, **override):
            fields = dict(rank=i, arm="both", step=1, n=1, path="_verify_from_shards",
                          prefill=False, tau=0.2, cut=True, digest="same", admitted=[4],
                          verified=[2], copy_offered=[3], committed=[3])
            return io.StringIO(json.dumps({**fields, **override}) + "\n")

        for size in (3, 4):
            streams = [rank(i) for i in range(size)]
            _, totals, _ = compare(streams)
            self.assertEqual(totals["pruned"], 2)
            self.assertEqual(totals["copy_accepted"], 2)
            for last in (io.StringIO(), rank(0), rank(size - 1, digest="different")):
                with self.assertRaises(ValueError):
                    compare([rank(i) for i in range(size - 1)] + [last])
            with self.assertRaises(ValueError):
                compare([rank(i, committed=[4]) for i in range(size)])

    def test_normal_profiles_have_no_release_hooks(self):
        profiles = [path for path in CANDIDATE.glob("*.json")
                    if path.stem.startswith(("tp", "pp")) and not path.stem.endswith("-dev")]
        self.assertGreaterEqual(len(profiles), 16)
        images = set()
        for path in profiles:
            with self.subTest(profile=path.name):
                cluster = read_cluster(str(path.relative_to(ROOT)))
                images.add(cluster["container"]["image"])
                self.assertFalse(CONTROLS.intersection(cluster["environment"]))
                # Twenty decoder layers, each reaching back 127 positions.
                span = 1 + 20 * (128 - 1)
                replay = int(cluster["environment"]["VLLM_DS41_CED_REPLAY_WINDOW"])
                self.assertEqual(replay, ((span + 127) // 128) * 128)
                for src, dst, *_ in cluster["container"]["mounts"]:
                    self.assertFalse(dst.endswith((".pth", ".py")), (src, dst))
                    self.assertNotIn("/experiments/", src)
                launch = json.dumps([cluster["environment"], cluster["container"], cluster["serve_args"]])
                for name in MODULES:
                    self.assertNotIn(name, launch)
        self.assertEqual(len(images), 1)

    def test_attached_diagnostics_use_only_read_only_mounts(self):
        for profile in ("prefill-trace", "register-index", "projection-check"):
            with self.subTest(profile=profile):
                self.check_trace(profile)

    def check_trace(self, profile):
        module = "spark_" + profile.replace("-", "_")
        path = ROOT / f"experiments/2026-12-12-c82-fidelity/tp4-{profile}.json"
        trace = read_cluster(str(path.relative_to(ROOT)))
        standard = read_cluster(str((CANDIDATE / "tp4.json").relative_to(ROOT)))
        self.assertEqual(trace["environment"], standard["environment"])
        mounts = trace["container"].pop("mounts")
        extras = [m for m in mounts if m[1].endswith((".pth", ".py"))]
        self.assertEqual([m for m in mounts if m not in extras],
                         standard["container"].pop("mounts"))
        self.assertEqual(trace["container"], standard["container"])
        self.assertEqual([(Path(dst).name, mode) for _, dst, mode in extras],
                         [(module + ".py", "ro"), ("zz_" + module + ".pth", "ro")])

    def test_diagnostic_entry_points_stay_external(self):
        for arm in ("activation", "router"):
            cluster = read_cluster(str((PROBES / f"tp4-{arm}.json").relative_to(ROOT)))
            self.assertEqual(cluster["environment"]["SPARK_DS41F_R14_CONTROL"], arm)
            mounts = {Path(dst).name: mode for _, dst, mode in cluster["container"]["mounts"]}
            self.assertEqual(mounts["spark_arithmetic_probe.py"], "ro")
            self.assertEqual(mounts["zz_spark_arithmetic_probe.pth"], "ro")
        package = ROOT / "packages/spark_ds41/spark_ds41"
        for path in package.rglob("*.py"):
            source = path.read_text()
            for symbol in ("SPARK_DS41F_R14_CONTROL", "SPARK_DS41F_R16_PROBE_HASH", "SPARK_DEAD_ARM",
                           "spark_arithmetic_probe", "spark_dead_probe", "spark_wo_probe"):
                self.assertNotIn(symbol, source, str(path))

    def test_r16_controls_use_only_the_candidate_image_and_read_only_hooks(self):
        baseline = read_cluster(str((CANDIDATE / "tp4.json").relative_to(ROOT)))
        for arm in ("wo", "both", "host", "device", "neither"):
            with self.subTest(arm=arm):
                path = R16 / f"tp4-{arm}.json"
                profile = read_cluster(str(path.relative_to(ROOT)))
                self.assertEqual(profile["container"]["image"], baseline["container"]["image"])
                mounts = {Path(dst).name: mode for _, dst, mode in profile["container"]["mounts"]
                          if dst.endswith((".pth", ".py"))}
                if arm == "wo":
                    self.assertEqual(mounts, {"spark_arithmetic_probe.py": "ro",
                                              "spark_wo_probe.py": "ro",
                                              "zz_spark_wo_probe.pth": "ro"})
                    self.assertEqual(profile["environment"], baseline["environment"])
                else:
                    self.assertEqual(mounts, {"spark_dead_probe.py": "ro",
                                              "zz_spark_dead_probe.pth": "ro"})
                    env = profile["environment"]
                    self.assertEqual(env["SPARK_DEAD_ARM"], arm)
                    self.assertEqual(env["SPARK_DS41F_DSPARK_DEAD_ROWS_TAU"], "0.2")
                    self.assertEqual(env["VLLM_SAMPLED_VERIFICATION"], "1")
                    self.assertEqual(env["VLLM_SINK_REJECTION"], "0")
                    self.assertNotIn("loop", profile)
                    self.assertNotIn("glp", profile)


if __name__ == "__main__":
    unittest.main()

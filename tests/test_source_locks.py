"""An experiment's upstream lock, source manifest, arm configs and results receipts pin
the same revisions, patch counts, patch heads, trees and patch ranges."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import spark_ds41f as spark

HISTORICAL_PROFILES = {
    "experiments/2026-10-03-tilelang-tp4-performance/round2-tilelang.json",
    "experiments/2026-10-03-tilelang-tp4-performance/tilelang.json",
    "experiments/2026-10-04-tilelang-1m/diagnostics/ctx0.json",
    "experiments/2026-10-04-tilelang-1m/diagnostics/seqs12.json",
    "experiments/2026-10-04-tilelang-1m/diagnostics/seqs16-4k.json",
    "experiments/2026-10-04-tilelang-1m/diagnostics/shapes8.json",
    "experiments/2026-10-23-next-release/rc2/cluster.json",
    "experiments/2026-10-23-next-release/rc3/cluster.json",
    # Restored #877/#976 LSA overlays extending config/cluster.json from the C36/C37 era before 1107 updated tilelang.tree.
    "experiments/2026-11-04-clustered-indexer/serving/candidate.json",
    "experiments/2026-11-04-clustered-indexer/serving/control.json",
    "experiments/2026-11-04-clustered-indexer/serving/restore.json",
    "experiments/2026-11-04-token-lsa/paged/aggressive-fast.json",
    "experiments/2026-11-04-token-lsa/paged/candidate.json",
    "experiments/2026-11-04-token-lsa/paged/control.json",
    "experiments/2026-11-04-token-lsa/paged/dense-1024-fast.json",
    "experiments/2026-11-04-token-lsa/paged/dense-1024.json",
    "experiments/2026-11-04-token-lsa/paged/dense-1536-fast.json",
    "experiments/2026-11-04-token-lsa/paged/dense-256.json",
    "experiments/2026-11-04-token-lsa/paged/restore.json",
    "experiments/2026-11-05-answer-quality/native-source-fast.json",
    "experiments/2026-11-05-answer-quality/source-1024-fast.json",
    "experiments/2026-11-05-block-load/full.json",
    "experiments/2026-11-05-block-load/native-source.json",
    "experiments/2026-11-05-block-load/native.json",
    "experiments/2026-11-05-block-summary/candidate.json",
    "experiments/2026-11-05-block-summary/control.json",
    "experiments/2026-11-05-block-summary/native.json",
    "experiments/2026-11-05-compact-runtime/candidate.json",
    "experiments/2026-11-05-dense-retention/candidate.json",
    "experiments/2026-11-05-direct-coarse-merge/candidate.json",
    "experiments/2026-11-05-fused-candidates/candidate.json",
    "experiments/2026-11-05-native-source/candidate.json",
    "experiments/2026-11-05-parallel-summary/candidate.json",
    "experiments/2026-11-05-prefill-only/candidate.json",
    "experiments/2026-11-05-query-reuse/full.json",
    "experiments/2026-11-05-query-reuse/native-source.json",
    "experiments/2026-11-05-query-reuse/native.json",
    "experiments/2026-11-05-selector-fitting/capture.json",
    "experiments/2026-11-06-optional-lsa/tp4-default-off.json",
    "experiments/2026-11-06-optional-lsa/tp4.json",
    # Ran on pre-r2 c61-decode (tree 42332c66ca46) before c61-r2 updated c61-decode/tp4-dev.json to db2b19659c29.
    "experiments/2026-11-18-ffn-prefetch-pace/tp4-pace-ref-dev.json",
    "experiments/2026-11-18-ffn-prefetch-pace/tp4-pace0-dev.json",
    "experiments/2026-11-18-ffn-prefetch-pace/tp4-pace50-dev.json",
    "experiments/2026-11-18-ffn-prefetch-pace/tp4-pace100-dev.json",
    # Historical pre-r26 bisect overlays pinning older canonical-vllm r56/r63 images.
    "experiments/2026-12-04-mixed-prefill-cupti/bisect-r56.json",
    "experiments/2026-12-04-mixed-prefill-cupti/bisect-r63.json",
    # Intermediate candidate-88 r1..r7 sub-round overlays before candidate-88-performance/tp4.json advanced to r9.
    "experiments/2026-12-22-cached-follow-up-yield/tp4-dev.json",
    "experiments/2026-12-22-cached-follow-up-yield/tp4.json",
    "experiments/2026-12-22-candidate-88-performance/prefetch-256/tp4.json",
    "experiments/2026-12-22-candidate-88-performance/priority/tp4.json",
    "experiments/2026-12-22-candidate-88-performance/regular-collectives/tp4.json",
    "experiments/2026-12-22-candidate-88-performance/segments-2/tp4.json",
    "experiments/2026-12-22-candidate-88-performance/tp4-prefetch-256.json",
    "experiments/2026-12-22-candidate-88-performance/tp4-priority.json",
    "experiments/2026-12-22-candidate-88-performance/tp4-regular-collectives.json",
    "experiments/2026-12-22-candidate-88-performance/tp4-segments-2.json",
    "experiments/2026-12-22-copy-resume-after-edit/tp4-dev.json",
    "experiments/2026-12-22-copy-resume-after-edit/tp4.json",
    "experiments/2026-12-22-pause-only-for-work/tp4-dev.json",
    "experiments/2026-12-22-pause-only-for-work/tp4.json",
    "experiments/2026-12-22-prefill-aligned-split/tp4-dev.json",
    "experiments/2026-12-22-prefill-aligned-split/tp4.json",
    "experiments/2026-12-22-prefill-idle-steering-overlap/tp4-dev.json",
    "experiments/2026-12-22-prefill-idle-steering-overlap/tp4.json",
    "experiments/2026-12-22-shortest-prompt-first/tp4-dev.json",
    "experiments/2026-12-22-shortest-prompt-first/tp4.json",
    "experiments/2026-12-23-early-image-resize/tp4-dev.json",
    "experiments/2026-12-23-early-image-resize/tp4.json",
    "experiments/2026-12-23-two-step-all-reduce/tp8-switched-dev.json",
    "experiments/2026-12-23-two-step-all-reduce/tp8-switched.json",
    "experiments/2026-12-23-two-step-sliced-send/one-step-dev/tp4.json",
    "experiments/2026-12-23-two-step-sliced-send/sliced-dev/tp4.json",
    "experiments/2026-12-23-two-step-sliced-send/tp3-switched.json",
    "experiments/2026-12-23-two-step-sliced-send/tp3-triangle-4k.json",
    "experiments/2026-12-23-two-step-sliced-send/tp3-triangle.json",
    "experiments/2026-12-23-two-step-sliced-send/tp4-one-step.json",
    "experiments/2026-12-23-two-step-sliced-send/tp4-switched.json",
    "experiments/2026-12-23-two-step-sliced-send/tp4-two-step.json",
    "experiments/2026-12-23-two-step-sliced-send/tp4.json",
    "experiments/2026-12-23-two-step-sliced-send/tp5-switched.json",
    "experiments/2026-12-23-two-step-sliced-send/tp6-switched.json",
    "experiments/2026-12-23-two-step-sliced-send/tp7-switched.json",
    "experiments/2026-12-23-two-step-sliced-send/tp8-switched-one-step.json",
    "experiments/2026-12-23-two-step-sliced-send/tp8-switched-two-step.json",
    "experiments/2026-12-23-two-step-sliced-send/tp8-switched.json",
    "experiments/2026-12-23-two-step-sliced-send/two-step-dev/tp4.json",
    # Record-only candidate-91 r1 sub-round probe overlays before candidate-91/tp1.json advanced to r4..r7.
    "experiments/2026-12-27-one-spark-limits/base.json",
    "experiments/2026-12-27-one-spark-limits/chunk-64k.json",
    "experiments/2026-12-27-one-spark-limits/copy30.json",
    "experiments/2026-12-27-one-spark-limits/gpu-marks-64k.json",
    "experiments/2026-12-27-one-spark-limits/gpu-marks.json",
    "experiments/2026-12-27-one-spark-limits/kv-to-slots.json",
    "experiments/2026-12-27-one-spark-limits/live-blocks.json",
    "experiments/2026-12-27-one-spark-limits/skip.json",
    "experiments/2026-12-27-one-spark-limits/start-marks.json",
    "experiments/2026-12-28-idle-expert-loads/base.json",
    "experiments/2026-12-28-idle-expert-loads/idle.json",
}

# Experiments whose locks pointed at a mutable series before per-experiment or later edits.
HISTORICAL_ROLLING_SERIES_LOCKS = {
    "experiments/2026-10-03-packed-bf16-head/tilelang-tp4/upstreams.lock.json",
    "experiments/2026-10-04-tilelang-gate-router/upstreams.lock.json",
    "experiments/2026-10-04-tilelang-mhc/upstreams.lock.json",
    "experiments/2026-10-04-tilelang-router/upstreams.lock.json",
    "experiments/2026-10-04-tilelang-sparknet/upstreams.lock.json",
    "experiments/2026-10-04-tilelang-vocab-heads/upstreams.lock.json",
    "experiments/2026-11-18-ffn-prefetch-pace/upstreams.lock.json",
}


class SourceLockTest(unittest.TestCase):
    def test_locks_and_manifests_pin_the_same_revisions_and_identifiers(self) -> None:
        checked, problems = 0, []
        lock_paths = [ROOT / "upstreams.lock.json", *sorted((ROOT / "experiments").rglob("upstreams.lock.json"))]
        for lock_path in lock_paths:
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            manifest_path = ROOT / lock.get("source_manifest", "")
            if not lock.get("source_manifest") or not manifest_path.is_file():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            checked += 1
            rel = lock_path.relative_to(ROOT).as_posix()
            for problem in spark.source_identifier_problems(lock, manifest):
                if rel in HISTORICAL_ROLLING_SERIES_LOCKS and "patch-set fingerprint differs" in problem:
                    continue
                problems.append(f"{rel}: {problem}")
        self.assertGreater(checked, 0)
        self.assertEqual(problems, [])

    def test_a_listed_cuda_toolkit_is_one_the_build_can_install(self) -> None:
        # sources.cuda_toolkit is optional; where a lock lists it, its version needs a
        # Dockerfile stage and its lockfile must parse (tests/test_build.py, CudaToolkitTest).
        lock_paths = [ROOT / "upstreams.lock.json", *sorted((ROOT / "releases").glob("*/upstreams.lock.json")),
                      *sorted((ROOT / "experiments").rglob("upstreams.lock.json"))]
        problems = []
        for lock_path in lock_paths:
            sources = json.loads(lock_path.read_text(encoding="utf-8")).get("sources", {})
            rel = lock_path.relative_to(ROOT).as_posix()
            problems += [f"{rel}: {problem}" for problem in spark.cuda_toolkit_problems(sources)]
        self.assertGreater(len(lock_paths), 3)
        self.assertEqual(problems, [])

    def test_arm_notes_and_expected_labels_match_locks_and_manifests(self) -> None:
        checked, problems = 0, []
        for path in sorted((ROOT / "experiments").rglob("*.json")):
            rel = path.relative_to(ROOT).as_posix()
            if rel in HISTORICAL_PROFILES or "/results/" in rel or "/bundles/" in rel or "/release-tests/" in rel:
                continue
            try:
                if path.stat().st_size > 65536:
                    continue
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict):
                continue
            if not spark.cluster_recipe.is_overlay(raw) and (
                "container" not in raw or "serve_args" not in raw
            ):
                continue
            try:
                cluster = spark.read_cluster(rel) if spark.cluster_recipe.is_overlay(raw) else raw
            except SystemExit:
                continue
            upstreams_rel = cluster.get("upstreams_config", "upstreams.lock.json")
            upstreams_path = ROOT / upstreams_rel
            if not upstreams_path.is_file():
                continue
            lock = json.loads(upstreams_path.read_text(encoding="utf-8"))
            manifest_path = ROOT / lock.get("source_manifest", "")
            if not lock.get("source_manifest") or not manifest_path.is_file():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            checked += 1
            for problem in spark.arm_note_problems(cluster, lock, manifest):
                problems.append(f"{rel}: {problem}")
            if cluster.get("kernel_backend") == "tilelang":
                for problem in spark.kernel_backend.source_problems(cluster, lock, manifest):
                    problems.append(f"{rel}: {problem}")
        self.assertGreater(checked, 0)
        self.assertEqual(problems, [])

    def test_candidate_results_and_verdicts_align_with_source_manifest(self) -> None:
        checked, problems = 0, []
        for results_path in sorted((ROOT / "experiments").rglob("candidate-*/results.json")):
            cand_dir = results_path.parent
            source_path = cand_dir / "source.json"
            if not source_path.is_file():
                continue
            results = json.loads(results_path.read_text(encoding="utf-8"))
            if not isinstance(results, dict) or "patch_head" not in results:
                continue
            source = json.loads(source_path.read_text(encoding="utf-8")).get("vllm", {})
            rel = results_path.relative_to(ROOT).as_posix()
            checked += 1
            for key in ("patch_head", "expected_tree", "patchset_sha256"):
                if key in results and key in source and results[key] != source[key]:
                    problems.append(f"{rel}: {key} {results[key]} != source.json {source[key]}")
            if "total_patches" in results and results["total_patches"] != source.get("patch_count"):
                problems.append(
                    f"{rel}: total_patches {results['total_patches']} != source.json patch_count {source.get('patch_count')}"
                )
            verdict_path = cand_dir / "verdict.json"
            if verdict_path.is_file():
                verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
                if "image_digest" in results and verdict.get("image") and results["image_digest"] != verdict["image"]:
                    problems.append(
                        f"{rel}: image_digest {results['image_digest']} != verdict.json image {verdict['image']}"
                    )
        self.assertGreater(checked, 0)
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()

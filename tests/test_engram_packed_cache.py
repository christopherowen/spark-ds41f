"""Source-identity checks for rank-compacted 264-v1 packed Engram caches (#1407)."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

PATH = (
    Path(__file__).resolve().parents[1]
    / "packages/spark_ds41/spark_ds41/engram_rows/packed_cache.py"
)
spec = importlib.util.spec_from_file_location("spark_ds41_packed_cache", PATH)
packed_cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packed_cache)


def _pack_264_v1(values: list[bytes], scales: list[bytes], starts: list[int], counts: list[int]) -> bytes:
    selected = [
        values[row] + scales[row]
        for start, count in zip(starts, counts)
        for row in range(start, start + count)
    ]
    total_pages = (
        len(selected) + packed_cache.PACKED_ROWS_PER_PAGE - 1
    ) // packed_cache.PACKED_ROWS_PER_PAGE
    buf = bytearray(total_pages * packed_cache.PACKED_PAGE_BYTES)
    for phys_r, row_bytes in enumerate(selected):
        off = packed_cache.packed_row_byte_offset(phys_r)
        buf[off : off + packed_cache.PACKED_ROW_BYTES] = row_bytes
    return bytes(buf)


class PackedEngramCacheIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.total_rows = 128
        self.w_offset = 37
        self.s_offset = 19
        self.starts = [4, 41, 90]
        self.counts = [17, 16, 11]  # 44 compacted rows -> 3 pages (last page has 14 rows + padding)
        self.packed_path = self.root / "engram-layer1-tp3-rank0.packed"
        self.w_a, self.s_a, self.expected_a = self._make_checkpoint("ckpt_1017", seed_bias=0)
        self.w_b, self.s_b, self.expected_b = self._make_checkpoint("ckpt_1214", seed_bias=97)
        self.assertEqual(len(self.expected_a), len(self.expected_b))

    def _make_checkpoint(self, name: str, *, seed_bias: int):
        ckpt_dir = self.root / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        values = [
            bytes((col + row + seed_bias) % 256 for col in range(packed_cache.ROW_BYTES))
            for row in range(self.total_rows)
        ]
        scales = [
            bytes(((col * 7 + row + seed_bias) % 254) + 1 for col in range(packed_cache.SCALE_BYTES))
            for row in range(self.total_rows)
        ]
        w_file = ckpt_dir / "model-00047-of-00048.safetensors"
        s_file = ckpt_dir / "model-00047-scales.safetensors"
        w_file.write_bytes(b"H" * self.w_offset + b"".join(values))
        s_file.write_bytes(b"S" * self.s_offset + b"".join(scales))
        packed_bytes = _pack_264_v1(values, scales, self.starts, self.counts)
        return w_file, s_file, packed_bytes

    def test_legacy_unstamped_cache_reuses_same_checkpoint_and_backfills_stamp(self):
        self.packed_path.write_bytes(self.expected_a)
        stamp_file = Path(packed_cache.stamp_path_for(str(self.packed_path)))
        self.assertFalse(stamp_file.exists())

        self.assertTrue(
            packed_cache.can_reuse_packed_table(
                str(self.packed_path),
                len(self.expected_a),
                str(self.w_a),
                self.w_offset,
                str(self.s_a),
                self.s_offset,
                self.starts,
                self.counts,
            )
        )
        self.assertTrue(stamp_file.is_file())

    def test_switching_checkpoint_with_identical_table_size_invalidates_legacy_and_stamped_cache(self):
        # 1. Pre-existing unstamped 1017 cache opened against 1214 weights -> rejected.
        self.packed_path.write_bytes(self.expected_a)
        self.assertFalse(
            packed_cache.can_reuse_packed_table(
                str(self.packed_path),
                len(self.expected_b),
                str(self.w_b),
                self.w_offset,
                str(self.s_b),
                self.s_offset,
                self.starts,
                self.counts,
            )
        )

        # 2. Stamped 1017 cache opened via a /models symlink retargeted to 1214 -> rejected.
        models_w = self.root / "mounted-weight.safetensors"
        models_s = self.root / "mounted-scale.safetensors"
        models_w.symlink_to(self.w_a)
        models_s.symlink_to(self.s_a)
        stamp = packed_cache.source_stamp(
            str(models_w), self.w_offset, str(models_s), self.s_offset, self.starts, self.counts
        )
        packed_cache.write_source_stamp(str(self.packed_path), stamp)
        self.assertTrue(
            packed_cache.can_reuse_packed_table(
                str(self.packed_path),
                len(self.expected_a),
                str(models_w),
                self.w_offset,
                str(models_s),
                self.s_offset,
                self.starts,
                self.counts,
            )
        )

        models_w.unlink()
        models_s.unlink()
        models_w.symlink_to(self.w_b)
        models_s.symlink_to(self.s_b)
        self.assertFalse(
            packed_cache.can_reuse_packed_table(
                str(self.packed_path),
                len(self.expected_b),
                str(models_w),
                self.w_offset,
                str(models_s),
                self.s_offset,
                self.starts,
                self.counts,
            )
        )

    def test_single_unsampled_interior_byte_edit_invalidates_via_stamp(self):
        self.packed_path.write_bytes(self.expected_a)
        stamp = packed_cache.source_stamp(
            str(self.w_a), self.w_offset, str(self.s_a), self.s_offset, self.starts, self.counts
        )
        packed_cache.write_source_stamp(str(self.packed_path), stamp)

        # Row 5 (local row 1 of first segment, not in {0, 4, 8, 12, 16}) changes on disk
        raw = bytearray(self.w_a.read_bytes())
        raw[self.w_offset + 5 * packed_cache.ROW_BYTES + 13] ^= 0xFF
        self.w_a.write_bytes(bytes(raw))

        self.assertFalse(
            packed_cache.can_reuse_packed_table(
                str(self.packed_path),
                len(self.expected_a),
                str(self.w_a),
                self.w_offset,
                str(self.s_a),
                self.s_offset,
                self.starts,
                self.counts,
            )
        )

    def test_corrupted_tail_padding_or_prepacked_mismatch_is_rejected(self):
        bad_pad = bytearray(self.expected_a)
        bad_pad[-1] = 1
        self.packed_path.write_bytes(bytes(bad_pad))
        self.assertFalse(
            packed_cache.can_reuse_packed_table(
                str(self.packed_path),
                len(self.expected_a),
                str(self.w_a),
                self.w_offset,
                str(self.s_a),
                self.s_offset,
                self.starts,
                self.counts,
                check_stamp=False,
            )
        )

    def test_prepare_for_repack_unlinks_stale_files_before_replacement(self):
        self.packed_path.write_bytes(self.expected_a)
        stamp = packed_cache.source_stamp(
            str(self.w_a), self.w_offset, str(self.s_a), self.s_offset, self.starts, self.counts
        )
        packed_cache.write_source_stamp(str(self.packed_path), stamp)
        packed_cache.prepare_for_repack(str(self.packed_path))
        self.assertFalse(self.packed_path.exists())
        self.assertFalse(Path(packed_cache.stamp_path_for(str(self.packed_path))).exists())


if __name__ == "__main__":
    unittest.main()

"""The order in which `cluster start` hands a node's free memory out."""
import ast
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from spark_ds41f import free_memory
from spark_ds41f.free_memory import HALF, HugePages, OrderTimeout, border_between_halves, wanted_order

IOMEM = """80000000-8007ffff : reserved
80080000-8655ffff : System RAM
  81000000-8344ffff : Kernel code
e0020000-f9ffffff : System RAM
ffd20000-2dfffffff : System RAM
323800000-207df6ffff : System RAM
20a0000000-20afffffff : PCI Bus 0000:00
"""
BORDER = 0x1080000000
MIB = 1 << 20


class BorderTest(unittest.TestCase):
    def test_border_is_64_gib_after_the_start_of_ram(self) -> None:
        self.assertEqual(border_between_halves(IOMEM), BORDER)

    def test_border_never_cuts_a_block(self) -> None:
        self.assertEqual(BORDER % (512 * MIB), 0)

    def test_another_memory_size_is_refused(self) -> None:
        for end in ("107df6ffff", "407df6ffff"):
            with self.subTest(end=end), self.assertRaises(RuntimeError):
                border_between_halves(IOMEM.replace("207df6ffff", end))

    def test_addresses_hidden_from_other_users_are_refused(self) -> None:
        with self.assertRaises(RuntimeError):
            border_between_halves("00000000-00000000 : System RAM\n")


class OrderTest(unittest.TestCase):
    def shuffled(self, size: int, lower: int, upper: int) -> list:
        blocks = [(BORDER - (i + 1) * size, size) for i in range(lower)] + [(BORDER + i * size, size) for i in range(upper)]
        return sorted(blocks, key=lambda b: (b[0] // size) * 2654435761 % 2**32)

    def test_one_half_then_the_other_at_every_block_size(self) -> None:
        for size in (2 * MIB, 32 * MIB, 512 * MIB):
            with self.subTest(size=size):
                blocks = self.shuffled(size, 50, 60)
                ordered = wanted_order(blocks, BORDER)
                halves = [address >= BORDER for address, _ in ordered]
                self.assertEqual(halves, [True] * 60 + [False] * 50)
                self.assertEqual(sorted(ordered), sorted(blocks))
                self.assertEqual(ordered[:60], sorted(ordered[:60]))

    def test_the_half_with_more_free_memory_comes_first(self) -> None:
        blocks = self.shuffled(512 * MIB, 3, 0) + self.shuffled(2 * MIB, 0, 200)
        self.assertLess(wanted_order(blocks, BORDER)[0][0], BORDER)

    def test_nothing_free(self) -> None:
        self.assertEqual(wanted_order([], BORDER), [])


class ScriptTest(unittest.TestCase):
    def test_runs_alone_on_a_node(self) -> None:
        tree = ast.parse(Path(free_memory.__file__).read_text(encoding="utf-8"))
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertLessEqual({name.split(".")[0] for name in names}, sys.stdlib_module_names)

    def test_halves_are_64_gib(self) -> None:
        self.assertEqual(HALF, 64 * 1024 * MIB)

    def test_release_unmaps_before_zeroing_hugepage_pool(self) -> None:
        events = []

        class FakeLibc:
            def mmap(self, *_args):
                events.append("mmap")
                return 0x200000000

            def madvise(self, _addr, _length, advice):
                events.append(("madvise", advice))
                raise OrderTimeout("ordering free memory exceeded 50 s")

            def munmap(self, addr, length):
                events.append(("munmap", addr, length))
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pool_file = Path(tmp) / "nr_hugepages"
            pool_file.write_text("0\n", encoding="utf-8")

            orig_resize = HugePages.resize

            def tracked_resize(page_obj, count: int) -> int:
                events.append(("resize", count))
                return orig_resize(page_obj, count)

            with (
                mock.patch.object(free_memory, "HUGE_PAGES", str(pool_file)),
                mock.patch.object(HugePages, "resize", tracked_resize),
            ):
                pages = HugePages(FakeLibc(), 2048, 4 * MIB)
                pool_file.write_text("2\n", encoding="utf-8")
                pages.count = 2
                try:
                    with self.assertRaises(OrderTimeout):
                        pages.addresses()
                finally:
                    pages.release()
                self.assertEqual(pool_file.read_text(encoding="utf-8"), "0")

        self.assertIn(("munmap", 0x200000000, 4 * MIB), events)
        self.assertLess(
            events.index(("munmap", 0x200000000, 4 * MIB)),
            len(events) - 1 - events[::-1].index(("resize", 0)),
        )


if __name__ == "__main__":
    unittest.main()

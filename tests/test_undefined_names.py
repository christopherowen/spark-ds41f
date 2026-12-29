"""Every name that a function of the serving package reads is there.

Two changes can merge without a conflict and still leave a line that reads a variable which the
other change took away. Python notices when the line runs, which may first be in an engine."""

from __future__ import annotations

import builtins
import symtable
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "packages/spark_ds41/spark_ds41"
KNOWN = {*dir(builtins), "__file__", "__path__"}


def tables(table: symtable.SymbolTable):
    yield table
    for child in table.get_children():
        yield from tables(child)


def undefined_names(source: str) -> list[str]:
    """What the functions and classes of a module read but neither they, the module nor Python
    itself define, as ``name in function``."""
    module, *inner = tables(symtable.symtable(source, "module", "exec"))
    defined = {symbol.get_name() for symbol in module.get_symbols()
               if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()}
    defined |= {symbol.get_name() for table in inner for symbol in table.get_symbols()
                if symbol.is_declared_global() and symbol.is_assigned()}
    return [f"{symbol.get_name()} in {table.get_name()}" for table in inner
            for symbol in table.get_symbols()
            if symbol.is_global() and symbol.is_referenced()
            and symbol.get_name() not in defined | KNOWN]


class UndefinedNamesTest(unittest.TestCase):
    def test_a_line_that_outlived_its_variable_is_found(self) -> None:
        merged = ("import math\n"
                  "def run(ids):\n"
                  "    counts = math.fsum(ids)\n"
                  "    if ids:\n"
                  "        counts = len(valid)\n"
                  "    return counts\n")
        self.assertEqual(undefined_names(merged), ["valid in run"])
        self.assertEqual(undefined_names(merged.replace("len(valid)", "len(ids)")), [])

    def test_the_serving_package_reads_no_missing_name(self) -> None:
        found = {str(path.relative_to(PACKAGE)): names for path in sorted(PACKAGE.rglob("*.py"))
                 if (names := undefined_names(path.read_text()))}
        self.assertEqual(found, {})


if __name__ == "__main__":
    unittest.main()

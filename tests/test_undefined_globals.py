"""Guard against undefined global names in spark_ds41, spark_ds41f, and scripts."""

from __future__ import annotations

import ast
import builtins
import pathlib
import symtable
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

SYNTHETIC_AND_BUILTIN_NAMES = set(dir(builtins)) | {
    "__annotations__",
    "__annotate__",
    "__cached__",
    "__conditional_annotations__",
    "__doc__",
    "__file__",
    "__loader__",
    "__name__",
    "__package__",
    "__path__",
    "__spec__",
}


def _direct_and_star_targets(
    path: pathlib.Path,
) -> tuple[set[str], list[pathlib.Path]]:
    if not path.exists():
        return set(), []
    src = path.read_text(encoding="utf-8")
    top = symtable.symtable(src, str(path), "exec")
    names = {
        sym.get_name()
        for sym in top.get_symbols()
        if sym.is_assigned() or sym.is_imported() or sym.is_namespace()
    }
    targets: list[pathlib.Path] = []
    tree = ast.parse(src, filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            target = _resolve_import_from(path, node.module, node.level)
            if target is not None:
                targets.append(target)
    return names, targets


def _module_exports(
    path: pathlib.Path,
    cache: dict[pathlib.Path, tuple[set[str], list[pathlib.Path]]],
) -> set[str]:
    visited: set[pathlib.Path] = set()
    stack = [path]
    out: set[str] = set()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        if cur not in cache:
            cache[cur] = _direct_and_star_targets(cur)
        direct, targets = cache[cur]
        out |= direct
        stack.extend(targets)
    return out


def _resolve_import_from(
    current: pathlib.Path, module: str | None, level: int
) -> pathlib.Path | None:
    if level > 0:
        base = current.parent
        for _ in range(level - 1):
            base = base.parent
        rel_parts = module.split(".") if module else []
        candidate_dir = base.joinpath(*rel_parts)
    elif module:
        rel_parts = module.split(".")
        candidate_dir = REPO_ROOT.joinpath(*rel_parts)
        if not candidate_dir.exists() and not candidate_dir.with_suffix(".py").exists():
            pkg_candidate = REPO_ROOT / "packages" / "spark_ds41" / pathlib.Path(*rel_parts)
            if pkg_candidate.exists() or pkg_candidate.with_suffix(".py").exists():
                candidate_dir = pkg_candidate
    else:
        return None
    py_file = candidate_dir.with_suffix(".py")
    if py_file.exists():
        return py_file
    init_file = candidate_dir / "__init__.py"
    if init_file.exists():
        return init_file
    return None


REBOUND_SPARK_SUBMODULES = {
    "spark_ds41f/config.py",
    "spark_ds41f/doctor.py",
    "spark_ds41f/cluster.py",
    "spark_ds41f/build.py",
    "spark_ds41f/bench.py",
    "spark_ds41f/cli.py",
}


def undefined_globals_in_file(
    path: pathlib.Path,
    export_cache: dict[pathlib.Path, tuple[set[str], list[pathlib.Path]]],
) -> list[str]:
    src = path.read_text(encoding="utf-8")
    top = symtable.symtable(src, str(path), "exec")
    defined_at_module = set(_module_exports(path, export_cache))
    rel = path.relative_to(REPO_ROOT).as_posix()
    if rel in REBOUND_SPARK_SUBMODULES:
        defined_at_module |= _module_exports(
            REPO_ROOT / "spark_ds41f/__init__.py", export_cache
        )

    # If a non-local wildcard import (e.g. from external library) is used, skip only if unresolved.
    tree = ast.parse(src, filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            if _resolve_import_from(path, node.module, node.level) is None:
                return []

    missing: set[str] = set()

    def walk(table: symtable.SymbolTable, enclosing_defs: set[str]) -> None:
        local_defs = set(enclosing_defs)
        if table.get_type() != "class":
            for sym in table.get_symbols():
                if (
                    sym.is_assigned()
                    or sym.is_imported()
                    or sym.is_parameter()
                    or sym.is_namespace()
                ):
                    local_defs.add(sym.get_name())
        for sym in table.get_symbols():
            name = sym.get_name()
            if sym.is_global() and not sym.is_assigned() and not sym.is_imported():
                if (
                    name not in defined_at_module
                    and name not in SYNTHETIC_AND_BUILTIN_NAMES
                    and name not in local_defs
                ):
                    missing.add(f"{table.get_name()}:{table.get_lineno()}:{name}")
        for child in table.get_children():
            walk(child, local_defs)

    walk(top, defined_at_module)
    return sorted(missing)


class UndefinedGlobalsTests(unittest.TestCase):
    def test_no_undefined_globals_across_runtime_and_cli_modules(self) -> None:
        export_cache: dict[pathlib.Path, set[str]] = {}
        failures: dict[str, list[str]] = {}
        for root_rel in ("packages/spark_ds41/spark_ds41", "spark_ds41f", "scripts"):
            root = REPO_ROOT / root_rel
            for py_path in sorted(root.rglob("*.py")):
                missing = undefined_globals_in_file(py_path, export_cache)
                if missing:
                    failures[str(py_path.relative_to(REPO_ROOT))] = missing
        self.assertEqual(failures, {})

    def test_attention_sp_complete_queries_binds_preallocated_workspace(self) -> None:
        attn_path = (
            REPO_ROOT
            / "packages/spark_ds41/spark_ds41/model/attention.py"
        )
        src = attn_path.read_text(encoding="utf-8")
        top = symtable.symtable(src, str(attn_path), "exec")
        top_imports = {s.get_name() for s in top.get_symbols() if s.is_imported()}
        self.assertIn("current_preallocated_workspace", top_imports)
        self.assertNotIn("_Mxfp8AttnOut", src)


if __name__ == "__main__":
    unittest.main()

import contextlib
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder
import os
from pathlib import Path
import sys
import tempfile

import pytest
import vllm
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.platforms import current_platform

_SPARK_TESTS = Path(__file__).resolve().parent
if str(_SPARK_TESTS.parent) not in sys.path:
    sys.path.insert(0, str(_SPARK_TESTS.parent))
_VLLM_TESTS = next(
    (
        p
        for p in (
            Path(vllm.__file__).resolve().parents[1] / "tests",
            Path("/opt/spark-ds41f/candidate/vllm/tests"),
        )
        if p.is_dir()
    ),
    Path(vllm.__file__).resolve().parents[1] / "tests",
)


class _MergedTestsFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("tests", "tests_spark"):
            parts: list[str] = []
        elif fullname.startswith("tests."):
            parts = fullname.split(".")[1:]
        elif fullname.startswith("tests_spark."):
            parts = fullname.split(".")[1:]
        else:
            return None
        parent_rel = Path(*parts[:-1]) if len(parts) > 1 else Path()
        rel = Path(*parts) if parts else Path()
        search = [
            str(base / parent_rel if parts else base.parent)
            for base in (_SPARK_TESTS, _VLLM_TESTS)
            if (base / parent_rel if parts else base).is_dir()
        ]
        if fullname == "tests_spark":
            # Map top-level tests_spark directly to _SPARK_TESTS
            spec = PathFinder.find_spec("tests", [str(_SPARK_TESTS.parent)], target)
            if spec is not None:
                spec.name = "tests_spark"
            return spec
        spec = PathFinder.find_spec(
            "tests." + ".".join(parts) if parts else "tests", search, target
        )
        if spec is not None:
            spec.name = fullname
            if spec.submodule_search_locations is not None:
                locs = list(spec.submodule_search_locations)
                for base in (_SPARK_TESTS, _VLLM_TESTS):
                    cand = base / rel
                    if cand.is_dir() and str(cand) not in locs:
                        locs.append(str(cand))
                spec.submodule_search_locations[:] = locs
        return spec


if True:
    for _mod_name, _mod in list(sys.modules.items()):
        if (_mod_name == "tests" or _mod_name.startswith("tests.")) and hasattr(
            _mod, "__path__"
        ):
            _rel = Path(*_mod_name.split(".")[1:])
            for _base in (_SPARK_TESTS, _VLLM_TESTS):
                _cand = _base / _rel
                if _cand.is_dir() and str(_cand) not in _mod.__path__:
                    _mod.__path__.append(str(_cand))
    if not any(type(f).__name__ == "_MergedTestsFinder" for f in sys.meta_path):
        sys.meta_path.insert(0, _MergedTestsFinder())


@pytest.fixture
def default_vllm_config():
    with set_current_vllm_config(VllmConfig()):
        yield


@pytest.fixture
def dist_init():
    fd, temp_file = tempfile.mkstemp()
    os.close(fd)
    try:
        with set_current_vllm_config(VllmConfig()):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{temp_file}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            initialize_model_parallel(1, 1)
            yield
        cleanup_dist_env_and_memory()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_file)


def pytest_configure(config):
    config.addinivalue_line("markers", "cpu_test: CPU-only unit test")
    config.addinivalue_line("markers", "distributed: multi-GPU distributed test")
    config.addinivalue_line("markers", "skip_global_cleanup: skip global cleanup")

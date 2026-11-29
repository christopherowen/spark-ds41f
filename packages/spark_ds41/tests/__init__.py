from pathlib import Path
import pkgutil

import vllm

__path__ = pkgutil.extend_path(__path__, __name__)
_vllm_tests = Path(vllm.__file__).resolve().parents[1] / "tests"
if _vllm_tests.is_dir() and str(_vllm_tests) not in __path__:
    __path__.append(str(_vllm_tests))

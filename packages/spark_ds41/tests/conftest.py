# SPDX-License-Identifier: Apache-2.0
import importlib.util
import pathlib
import sys
import types

_HERE = pathlib.Path(__file__).resolve().parent
for _p in (_HERE, _HERE / "kernels", _HERE / "kernels" / "attention"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

if "tests_spark" not in sys.modules:
    _pkg = types.ModuleType("tests_spark")
    _pkg.__path__ = [str(_HERE)]
    sys.modules["tests_spark"] = _pkg
for _sub in ("kernels", "kernels.attention", "kernels.moe", "kernels.quantization"):
    _mod_name = f"tests_spark.{_sub}"
    if _mod_name not in sys.modules:
        _sub_mod = types.ModuleType(_mod_name)
        _sub_mod.__path__ = [str(_HERE.joinpath(*_sub.split(".")))]
        sys.modules[_mod_name] = _sub_mod

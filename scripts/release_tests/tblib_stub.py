"""pytest plugin: tblib and async-test fallback where the serving image lacks test extras.

tests/conftest.py imports tblib and calls pickling_support.install(), which lets an
exception raised in a worker process carry its traceback when pickled back to the test.
The serving image does not install test extras; without the stand-in the conftest cannot
load at all. With it, worker failures still raise, carrying their message only.

Upstream entrypoint and engine tests also define ``async def test_*`` coroutines without
``pytest-asyncio`` installed in the serving image; ``pytest_pyfunc_call`` runs them via
``asyncio.run`` so async seam tests execute instead of failing unrun.
"""
import asyncio
import inspect
import sys
import types

try:
    import tblib  # noqa: F401
except ImportError:
    tblib = types.ModuleType("tblib")
    pickling_support = types.ModuleType("tblib.pickling_support")
    pickling_support.install = lambda *args, **kwargs: None
    tblib.pickling_support = pickling_support
    sys.modules["tblib"] = tblib
    sys.modules["tblib.pickling_support"] = pickling_support

try:
    import pytest
except ImportError:
    pytest = None

if pytest is not None and hasattr(pytest, "hookimpl"):
    try:
        import pytest_asyncio  # noqa: F401
    except ImportError:
        def pytest_configure(config):
            config.addinivalue_line("markers", "asyncio: run async test via asyncio.run")

        @pytest.hookimpl(tryfirst=True)
        def pytest_pyfunc_call(pyfuncitem):
            if inspect.iscoroutinefunction(pyfuncitem.obj):
                argnames = getattr(getattr(pyfuncitem, "_fixtureinfo", None), "argnames", ())
                kwargs = {name: pyfuncitem.funcargs[name] for name in argnames if name in pyfuncitem.funcargs}
                asyncio.run(pyfuncitem.obj(**kwargs))
                return True
            return None

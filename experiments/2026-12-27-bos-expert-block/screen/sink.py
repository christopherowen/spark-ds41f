"""Screen only: the detector and the hold off. Mounted over ``spark_ds41/sampling/sink.py``; the branch's own file is
mounted at ``/bos/sink.py`` and runs here with no calibrated model."""
_SOURCE = "/bos/sink.py"
exec(compile(open(_SOURCE).read(), _SOURCE, "exec"))
SINK_CONFIGS.clear()  # noqa: F821

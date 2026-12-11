"""Check SPARK_NANWATCH_CONTAIN on a release image (CPU only).

Runs the scheduler's quarantine on one corrupted request and sends the resulting error
through the engine-to-API-server msgpack hop, as candidate-82's
test_scheduler_mixin_corruption_error_crosses_engine_output_decoder does. Without the
switch a release before candidate-82 fails the decode (the API server's crash); with it
the error decodes. Prints one line: the error's type and whether it decoded.

    docker run --rm --entrypoint python3 \
      -e SPARK_NANWATCH=1 -e SPARK_NANWATCH_CONTAIN=1 \
      -v $PWD/nanwatch/spark_nanwatch.py:/usr/local/lib/python3.14/dist-packages/spark_nanwatch.py:ro \
      -v $PWD/nanwatch/zz_spark_nanwatch.pth:/usr/local/lib/python3.14/dist-packages/zz_spark_nanwatch.pth:ro \
      -v $PWD/nanwatch/contain_check.py:/check.py:ro spark-ds41f:1209 /check.py
"""

from types import SimpleNamespace

from spark_ds41.sampling.sink import SinkEvent, SinkOutcome, SinkRow
from spark_ds41.scheduler.mixin import SparkSchedulerMixin
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


class DummyScheduler(SparkSchedulerMixin):
    def __init__(self):
        self.requests = {}
        self.grammar_compile_error_reqs = {}
        self.errors = None

    def update_from_output(self, scheduler_output, model_runner_output):
        self.errors = dict(self.grammar_compile_error_reqs)
        return "ok"


sched = DummyScheduler()
sched.requests = {
    "req-1": SimpleNamespace(
        request_id="req-1",
        num_output_tokens=568,
        num_stale_output_tokens=0,
        sink_provisional=None,
        sink_provisional_logprobs=None,
        sink_draft_zero=False,
        is_finished=lambda: False,
    )
}
mro = SimpleNamespace(
    req_ids=["req-1"],
    sampled_token_ids=[[7]],
    sink_events={
        "req-1": SinkEvent(
            SinkOutcome.CORRUPTED, SinkRow.DRAFT_ZERO, 0, -1, value=2147483647, value_row=0
        )
    },
)
assert sched.update_from_output(SimpleNamespace(num_scheduled_tokens={"req-1": 6}), mro) == "ok"
error = sched.errors["req-1"]
frames = MsgpackEncoder().encode(
    EngineCoreOutputs(
        outputs=[
            EngineCoreOutput(
                request_id="req-1", new_token_ids=[], finish_reason=FinishReason.ERROR, error=error
            )
        ]
    )
)
try:
    decoded = MsgpackDecoder(EngineCoreOutputs).decode(frames)
    ok = decoded.outputs[0].finish_reason == FinishReason.ERROR and decoded.outputs[0].error == error
    print(f"contain_check: error {type(error).__name__}; decoded {'ok' if ok else 'MISMATCH'}")
except Exception as exc:  # the release's failure: the API server's output handler dies here
    print(f"contain_check: error {type(error).__name__}; decode failed: {type(exc).__name__}: {exc}")

"""Exercise the image's MessagePack and HTTP failure path without a serving engine."""
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from spark_ds41.sampling.sink import SinkEvent, SinkOutcome, SinkRow
from spark_ds41.scheduler.mixin import SparkSchedulerMixin
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


class Scheduler(SparkSchedulerMixin):
    def __init__(self):
        self.grammar_compile_error_reqs = {}
        self.requests = {
            key: SimpleNamespace(
                request_id=key, num_output_tokens=position, num_stale_output_tokens=0,
                sink_provisional=None, sink_provisional_logprobs=None,
                sink_draft_zero=False, is_finished=lambda: False,
            )
            for key, position in (("bad", 11430), ("good", 8))
        }

    def update_from_output(self, scheduler_output, model_runner_output):
        return EngineCoreOutputs(outputs=[
            EngineCoreOutput(
                request_id=key, new_token_ids=ids,
                finish_reason=FinishReason.ERROR if key in self.grammar_compile_error_reqs else None,
                error=self.grammar_compile_error_reqs.get(key),
            )
            for key, ids in zip(model_runner_output.req_ids, model_runner_output.sampled_token_ids)
        ])


def replay():
    raw = SimpleNamespace(
        req_ids=["bad", "good"], sampled_token_ids=[[7], [47]],
        sink_events={"bad": SinkEvent(SinkOutcome.CORRUPTED, SinkRow.DRAFT_ZERO, 0,
                                      -1, value=2147483647, value_row=0)},
    )
    step = SimpleNamespace(num_scheduled_tokens={"bad": 6, "good": 2})
    outputs = Scheduler().update_from_output(step, raw)
    frames = MsgpackEncoder().encode(outputs)
    bad, good = MsgpackDecoder(EngineCoreOutputs).decode(frames).outputs
    assert bad.new_token_ids == [] and bad.finish_reason == FinishReason.ERROR
    assert good.error is None and good.new_token_ids == [47]
    return bad, good


def main():
    app = FastAPI()
    init_exception_handler(app)
    bad, good = replay()

    @app.get("/bad")
    async def fail():
        raise bad.error.to_exception()

    @app.get("/good")
    async def succeed():
        return good.new_token_ids

    with TestClient(app) as client:
        assert client.get("/good").json() == [47]
        response = client.get("/bad")
        assert response.status_code == 500, response.status_code
        error = response.json()["error"]
        assert error["message"] == bad.error.message
        assert "incident=" in error["message"] and "11430" in error["message"]
        assert "scheduled_tokens=6" in error["message"]
        assert client.get("/good").json() == [47]
    print("peer intact, HTTP 200 / 500 / 200, incident and position intact")


if __name__ == "__main__":
    main()

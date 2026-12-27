# SPDX-License-Identifier: Apache-2.0
"""Steps the streams get while a 130k document is read, in the step loop of
``tests/test_deep_prompt_pacing.py``. No GPU and no vLLM. From the repository root:

    python3 experiments/2026-12-26-prefill-two-steps-a-pause/count_steps.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests import test_deep_prompt_pacing as pacing  # noqa: E402

DOCUMENT, CHUNK, NODES = 130_000, 33_152, 8


def steps(mixin, streams, profile):
    document = pacing._prompt(0, DOCUMENT)
    scheduler = pacing._scheduler(mixin, document, streams, chunk=CHUNK)
    scheduler._prefill_segments_cfg.max_interleave_steps = profile
    scheduler.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=NODES)
    )
    count = 0
    while document.num_computed_tokens < DOCUMENT:
        count += pacing._step(scheduler, document)[0]
    return count


def main():
    case = pacing.DeepPromptPacingTest
    case.setUpClass()
    pacing._install_request_status_for_call(case.status)
    print("streams  profile says 1  profile says nothing")
    for streams in (4, 8, 9, 16):
        one, rule = steps(case.mixin, streams, 1), steps(case.mixin, streams, None)
        print(f"{streams:7}  {one:14}  {rule:20}")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Steps the streams get while a prompt is read, in the step loop of
``tests/test_deep_prompt_pacing.py``. No GPU and no vLLM. From the repository root:

    python3 experiments/2026-12-26-prefill-two-steps-a-pause/count_steps.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests import test_deep_prompt_pacing as pacing  # noqa: E402

CHUNK, NODES = 33_152, 8
# (cached history, new tokens): documents, and the new parts we measured
PROMPTS = [(0, 130_000), (0, 32_769), (0, 32_768)]
PROMPTS += [(h, n) for h in (39_680, 59_392) for n in (4_300, 6_000, 8_000, 12_000, 24_000)]


def steps(mixin, history, new, streams, profile):
    prompt = pacing._prompt(history, history + new)
    prompt.prefill_stats = SimpleNamespace(num_prompt_tokens=history + new, num_computed_tokens=new)
    scheduler = pacing._scheduler(mixin, prompt, streams, chunk=CHUNK)
    scheduler._prefill_segments_cfg.max_interleave_steps = profile
    scheduler.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=NODES)
    )
    count = 0
    while prompt.num_computed_tokens < history + new:
        count += pacing._step(scheduler, prompt)[0]
    return count


def main():
    case = pacing.DeepPromptPacingTest
    case.setUpClass()
    pacing._install_request_status_for_call(case.status)
    print("history  new tokens  streams  profile says 1  profile says nothing")
    for history, new in PROMPTS:
        for streams in (4, 8, 9, 16) if new == 130_000 else (8,):
            one, rule = (steps(case.mixin, history, new, streams, p) for p in (1, None))
            print(f"{history:7}  {new:10}  {streams:7}  {one:14}  {rule:20}")


if __name__ == "__main__":
    main()

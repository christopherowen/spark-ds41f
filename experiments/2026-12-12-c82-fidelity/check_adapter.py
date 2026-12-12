"""Run both scoring paths on CPU with deterministic synthetic logits, without a model."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
import reference


def main(cases):
    def model(tokens, start_pos):
        # The target must never be present in the reference prefix.
        assert start_pos == 0 and tokens.shape[0] == 1
        ids = next(t for t in cases.values() if len(t) == tokens.shape[1] + 1)
        assert tokens.tolist() == [ids[:-1]]
        logits = torch.full((1, 129280), -20.)
        logits[0, 7] = 2.
        logits[0, 99] = 1.
        return None, logits, None

    def evaluate(name, ids):
        lp = model(torch.tensor([ids[:-1]]), 0)[1][0].log_softmax(dim=0)
        last = {str(token): dict(rank=rank, logprob=float(lp[token]))
                for rank, token in [(3, ids[-1]), (1, 7), (2, 99)]}
        choice = dict(prompt_token_ids=ids, prompt_logprobs=[None] + [{}] * (len(ids) - 2) + [last])
        reply = dict(model=fidelity.MODEL, usage=dict(prompt_tokens=len(ids)), choices=[choice])
        return fidelity.completion_score(name, ids, reply)

    ref = fidelity.capture(cases, "deepseek", lambda name, ids: reference.next_score(model, ids, "cpu"))
    served = fidelity.capture(cases, "served", evaluate)
    for result in fidelity.compare(ref, served).values():
        assert not result["top_changed"] and result["target_logprob_delta"] == 0
        assert result["reference_gap"] == result["candidate_gap"]
    print(f"{len(cases)} CPU comparisons agreed on synthetic logits")


if __name__ == "__main__":
    main(fidelity.validate(fidelity.read(Path(sys.argv[1]))))

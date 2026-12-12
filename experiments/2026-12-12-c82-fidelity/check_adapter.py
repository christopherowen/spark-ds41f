"""Run both scoring paths on CPU with deterministic synthetic logits, without a model."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
import reference


def check_context(tokenizer_path):
    import hashlib
    from tokenizers import Tokenizer
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    import vllm
    import context_checks as ctx

    expected = Path("/opt/spark-ds41f/candidate/vllm/vllm")
    actual = Path(vllm.__file__).resolve().parent
    if actual != expected:
        raise RuntimeError(f"expected candidate vLLM at {expected}, imported {actual}. "
                           "Run python3 -P in the candidate image with its PYTHONPATH.")

    assert hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() == reference.TOKENIZER
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    assert tokenizer.decode(ctx.HEADER[1:]) == (
        "Look up the requested record in this register and copy its letter.\n")
    assert [tokenizer.decode([i]) for i in ctx.LETTERS] == [" A", " B", " C", " D"]
    assert len(set(tokenizer.decode([i]) for i in ctx.WORDS)) == 32
    for limit in (262144, 1048576):
        seen = 0
        for name, ids, offset in ctx.probes(limit):
            if len(ids) != limit - 1:
                continue
            query = tokenizer.decode(ids[-10:])
            entry = tokenizer.decode(ids[offset - 6:offset + 2])
            assert query.startswith("Requested record ") and query.endswith("\nAnswer:")
            key = query[len("Requested record "):-len("\nAnswer:")]
            assert entry == f"Record {key}:{tokenizer.decode([ids[offset]])}\n"

            def post(body):
                request = CompletionRequest.model_validate(body)
                assert request.prompt == ids[:len(request.prompt)]
                assert len(request.prompt) + request.max_tokens == limit
                assert request.logprob_token_ids == list(ctx.LETTERS)
                assert request.prompt_logprobs is None
                scores = {f"token_id:{t}": -3. for t in ctx.LETTERS}
                scores[f"token_id:{ids[offset]}"] = -.2
                generated = [ids[-1], ids[offset]][-request.max_tokens:]
                choice = dict(prompt_token_ids=request.prompt, token_ids=generated, finish_reason="length",
                              logprobs=dict(top_logprobs=[{"token_id:28": -.1}, scores][-len(generated):],
                                            token_logprobs=[-.1, -.2][-len(generated):]))
                return dict(model=request.model, choices=[choice],
                            usage=dict(prompt_tokens=len(request.prompt), completion_tokens=len(generated)))

            assert ctx.measure(name, ids, offset, post)["correct"]
            second = ctx.measure(name, ids, offset, post, continuation=True)
            assert second["prefix_matched"] and second["correct"]
            seen += 1
        assert seen == 3
        print(f"1017 template and candidate completion schema passed at {limit} tokens for all three depths")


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

        def post(body):
            prompt = body["prompt"]
            choice = dict(prompt_token_ids=prompt, token_ids=[7])
            if "prompt_logprobs" in body:
                assert prompt[:len(ids)] == ids and body["prompt_logprobs"] == 2
                rows = [None] * len(prompt)
                rows[len(ids) - 1] = last
                choice["prompt_logprobs"] = rows
            else:
                assert prompt == ids[:-1]
            return dict(model=fidelity.MODEL, usage=dict(prompt_tokens=len(prompt)), choices=[choice])

        row, checks = fidelity.position_checks(name, ids, post)
        controls[name] = checks
        return row

    ref = fidelity.capture(cases, "deepseek", lambda name, ids: reference.next_score(model, ids, "cpu"))
    controls = {}
    served = fidelity.capture(cases, "served", evaluate)
    served["controls"] = controls
    for result in fidelity.compare(ref, served).values():
        assert not result["top_changed"] and result["target_logprob_delta"] == 0
        assert not result["controls_changed"]
        assert result["reference_gap"] == result["candidate_gap"]
    print(f"{len(cases)} CPU comparisons agreed on synthetic logits")


if __name__ == "__main__":
    main(fidelity.validate(fidelity.read(Path(sys.argv[1]))))
    check_context(Path(sys.argv[2]))

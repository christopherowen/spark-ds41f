"""Short text check using the pinned 1017 model, one GPU, no server or converted tree.

Read only the routed experts and engram rows used by these four synthetic
controls. Keep the model's own forward pass, routing, normalization and
quantized kernels. The attention kernel runs in groups of 16 independent
heads with a single pipeline stage to fit the shared memory on SM121.
"""
import argparse
from contextlib import ExitStack
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
from hosted import CASES, require
import reference
from rsi_cases import CHAT_PREFIX, CHAT_SUFFIX


def name_for(source):
    return (source.removeprefix("model.").replace("self_attn", "attn").replace("mlp", "ffn")
            .replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias"))


def setup(snapshot, scratch):
    """Specialize only scheduling in a temporary copy of the hash-checked kernel."""
    folder = reference.check_source(snapshot)
    require(hashlib.sha256((snapshot / "tokenizer.json").read_bytes()).hexdigest() == reference.TOKENIZER,
            "wrong tokenizer")
    text = (folder / "kernel.py").read_text()
    before, section = text.split("def sparse_attn_kernel(", 1)
    body, after = section.split("def sparse_attn(", 1)
    require(body.count("num_stages = 2") == 1, "unexpected sparse attention schedule")
    body = body.replace("num_stages = 2", "num_stages = 1")
    (scratch / "kernel.py").write_text(before + "def sparse_attn_kernel(" + body + "def sparse_attn(" + after)
    sys.path[:0] = [str(scratch), str(folder)]


class Weights:
    def __init__(self, snapshot, stack):
        self.snapshot = snapshot
        self.stack = stack
        self.files = {}
        weights = fidelity.read(snapshot / "model.safetensors.index.json")["weight_map"]
        self.contents = {name_for(k): (f, k) for k, f in weights.items()}
        require(len(self.contents) == len(weights), "checkpoint names collide")
        self.count = 0

    def get(self, name):
        from safetensors.torch import safe_open
        f, key = self.contents[name]
        if f not in self.files:
            self.files[f] = self.stack.enter_context(safe_open(self.snapshot / f, framework="pt", device="cpu"))
        return self.files[f].get_tensor(key)

    def fill(self, module, prefix=""):
        import torch
        for field, p in module.named_parameters():
            name = prefix + field
            x = self.get(name)
            if name.endswith(".wo_a.weight"):
                scale = self.get(name.removesuffix("weight") + "scale")
                m, n = [a // b for a, b in zip(x.shape, scale.shape, strict=True)]
                require(m == n and n in (32, 128), f"{name}: unrecognized WO-A layout")
                tiles = x.unflatten(0, (-1, m)).unflatten(-1, (-1, n)).float()
                x = (tiles * scale[:, None, :, None].float()).reshape(x.shape).bfloat16()
            if x.dtype == torch.int8 and p.dtype == torch.float4_e2m1fn_x2:
                x = x.view(p.dtype)
            require(x.shape == p.shape and (x.dtype == p.dtype or
                    (p.dtype == torch.float32 and x.dtype == torch.bfloat16)),
                    f"{name}: checkpoint {x.dtype} {list(x.shape)}, model {p.dtype} {list(p.shape)}")
            # Bytewise transfer also works for the packed float4 dtype.
            # Stage file-backed pages on the host before transfer. Letting
            # device copies fault them in as the mapped file set grows makes
            # this check impractically slow on the shared-memory system.
            if x.dtype == p.dtype and x.element_size() == 1:
                p.view(torch.uint8).copy_(x.view(torch.uint8).clone())
            else:
                p.copy_(x.clone())
            self.count += 1


def build(snapshot, tokenizer, weights, *, max_batch_size=4):
    import torch
    import model
    from unittest.mock import patch
    original = model.Expert
    embedding = model.ParallelEngramEmbedding

    class Routed(torch.nn.Module):
        def __init__(self, args, kwargs):
            super().__init__()
            self.args, self.kwargs = args, kwargs

        def forward(self, *inputs):
            expert = original(*self.args, **self.kwargs)
            weights.fill(expert, self.prefix)
            return expert(*inputs)

    def expert(*args, **kwargs):
        if kwargs.get("dtype") is torch.float4_e2m1fn_x2:
            return Routed(args, kwargs)
        return original(*args, **kwargs)

    class Rows(torch.nn.Module):
        def __init__(self, count, dim):
            super().__init__()
            self.count, self.dim = count, dim

        def forward(self, indices):
            # Remap only the row addresses. Pass the original bytes and scales
            # through the reference embedding lookup and dequantization.
            selected = indices.flatten().cpu()
            require(int(selected.min()) >= 0 and int(selected.max()) < self.count,
                    f"{self.prefix}: invalid hash row")
            table = embedding(len(selected), self.dim)
            for field, p in table.named_parameters():
                x = weights.get(self.prefix + field)
                require(x.dtype == p.dtype and x.shape == (self.count, p.size(1)),
                        f"{self.prefix}{field}: unexpected table layout")
                p.view(torch.uint8).copy_(x.view(torch.uint8).index_select(0, selected))
            return table(torch.arange(len(selected), device=indices.device).view_as(indices))

    args = model.ModelArgs(**fidelity.read(snapshot / "inference/config.json"))
    args.max_seq_len, args.max_batch_size, args.temperature = 128, max_batch_size, 0.
    args.vision_n_layers = args.dspark_block_size = 0
    with patch.object(model, "Expert", expert), patch.object(model, "ParallelEngramEmbedding", Rows):
        net = model.Transformer(args, tokenizer)
    for name, module in net.named_modules():
        if isinstance(module, (Rows, Routed)):
            module.prefix = name + "."
    weights.fill(net)
    for i, block in enumerate(net.layers):
        if i % 5 == 0:
            block.register_forward_pre_hook(
                lambda *args, at=i: print("layer", at, "tensors", weights.count, flush=True))
    return net.eval()

def head_groups(attend):
    def compute(q, kv, sink, indices, scale):
        import torch
        require(q.size(2) == sink.numel() == 64, "unexpected head geometry")
        return torch.cat([attend(q[:, :, i:i + 16].contiguous(), kv, sink[i:i + 16], indices, scale)
                          for i in range(0, 64, 16)], dim=2)
    return compute


def completion(net, prompt, first, tokenizer):
    """Continue through EOS. The expected digits never enter the prompt."""
    tokens = [int(first.item())]
    for i in range(3):
        token, _, _ = net(prompt.new_tensor([[tokens[-1]]]), start_pos=prompt.size(1) + i)
        if int(token.item()) == tokenizer.eos_token_id:
            return dict(stopped=True, tokens=len(tokens),
                        correct=tokenizer.decode(tokens).strip() == str(37 * 41))
        tokens.append(int(token.item()))
    return dict(stopped=False, tokens=len(tokens), correct=False)


def run(snapshot, controls, out, *, projection=None):
    import torch
    from transformers import AutoTokenizer
    require(not out.exists(), "choose a new output file")
    with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
        setup(snapshot, Path(work))
        import model
        from unittest.mock import patch
        require(torch.cuda.device_count() == 1, "expected one isolated GPU")
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        data = fidelity.read(controls)
        require(set(data) == {"reference38", "reference39", "reference40", "plain"}, "missing control")
        for name, text in CASES:
            if name in data:
                ids = CHAT_PREFIX + tokenizer.encode(text, add_special_tokens=False) + CHAT_SUFFIX
                require(ids == data[name]["prompt"], f"{name}: mismatched chat template")
        expect = tokenizer.encode(str(37 * 41), add_special_tokens=False)[0]
        torch.set_default_dtype(torch.bfloat16)
        torch.set_num_threads(4)
        torch.manual_seed(33377335)
        weights = Weights(snapshot, stack)
        with torch.device("cuda"), torch.inference_mode(), patch.object(
                model, "sparse_attn", head_groups(model.sparse_attn)):
            faulthandler.dump_traceback_later(75, repeat=True)
            stack.callback(faulthandler.cancel_dump_traceback_later)
            if projection is not None:
                stack.enter_context(patch.object(model.RowParallelLinear, "forward", projection()))
            net = build(snapshot, tokenizer, weights)
            print("dense tensors", weights.count, "GPU bytes", torch.cuda.memory_allocated(), flush=True)
            result = {}
            for name in ("reference39", "reference38", "reference40", "plain"):
                row = data[name]
                x = torch.tensor([row["prompt"]], dtype=torch.long)
                tok, logits, _ = net(x, start_pos=0)
                lp = logits[0].float().log_softmax(-1)
                best = int(tok.item())
                require(lp.isfinite().all() and best == int(lp.argmax()), f"{name}: invalid prediction")
                stats = dict(history=fidelity.digest(row["prompt"]), winner=best,
                             top_lp=float(lp[best]), target_lp=float(lp[expect]),
                             same_winner=row["winner"] == best, first_correct=best == expect,
                             served_delta=row["lp"] - float(lp[row["winner"]]))
                print(name, stats["same_winner"], stats["first_correct"], stats["served_delta"],
                      stats["target_lp"] - stats["top_lp"], "peak bytes",
                      torch.cuda.max_memory_allocated(), flush=True)
                if projection is not None:
                    stats["completion"] = completion(net, x, tok, tokenizer)
                    print(name, "completion", stats["completion"], flush=True)
                result[name] = stats
            fidelity.save(out, dict(revision=fidelity.REVISION, cases=result, mp=1,
                                    peak=torch.cuda.max_memory_allocated()))
            if projection is not None:
                return int(any(not row["completion"]["correct"] for row in result.values()))
            return int(any(not row["first_correct"] or not row["same_winner"] for row in result.values()))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "controls", "out"):
        parser.add_argument(name, type=Path)
    sys.exit(run(**vars(parser.parse_args())))

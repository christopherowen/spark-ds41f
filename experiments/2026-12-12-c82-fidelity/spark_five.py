"""TP4 release-only paired experiment on the exact candidate r20 image.

Load private copies of the affected modules so TileLang can inspect the
actual source of each variant. Never write into site-packages or the JIT
cache by hand. The ordinary profiles do not mount or import this file.
"""
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import sys
import tempfile
import threading

PINS = {
    "model/glp.py": "17e6b20a33351fc0267e2fea2a516a4d439d5a1bac99260d93302861c6c3510a",
    "tilelang/glp.py": "c289776ee3aed17e4a82aadae6732f8307ba47694eed1dea64fffe0ad6e1c364",
    "model/attention.py": "b45cbd8a15557515f18943178c38e29db708471a202b9187983c70dec9b8402e",
    "model/compressor.py": "c91b1288551f9f8a376d3e1aec43d24675f6b9301b7d89fd9ce2d1625c16bb3a",
    "model/model.py": "1c3f0e4e2352bcac0dd449aca47ae4c4f427b23706ad28fdf9619493ceb170ce",
    "tilelang/mhc.py": "f4a101e8f359814955d30d4516336cae9b60e71c919c50cf1c950f2c22f59e36",
    "tilelang/attention.py": "b1484dd78408c05410c745ca53d77a83b20d7b3bf563b706beba02b68b0791a2",
    "tilelang/indexer.py": "0f4a8a5992219f74bad62487940c99ef0a2cfa4f6b4e83bb3197df26390b0638",
    "tilelang/router.py": "4e893d9b84779f2558a6e87ab48980e7ce0c723061b44fbd433f0bcbc0c675e0",
    "tilelang/compress.py": "ed284e6dee2246ba3c4572d24654ecadbd87f354ca05d6e7431a2a2e182bdd8b",
    "spark_tp4_sums.py": "102b6a6f7b7a797b239fb20aba83b5eab6eec9c727e25af290ae17bbbf9e573f",
    "spark_projection_check.py": "26d002d5574267270e1ff6cac25ed662c4e783a9fc3424ac23efef8fd27b21c4"
}
ARMS = ("control", "before", "after")
_state = threading.local()


def require(value, message):
    if not value:
        raise RuntimeError(f"TP4 joint rounding: {message}")


def change(text, old, new):
    require(old in text, f"source pattern missing {old[:64]!r}")
    return text.replace(old, new)


def router(text):
    # Narrow the target only, immediately before softplus and selection,
    # after the final split-K sum for small rows. Leave the draft unchanged.
    text = change(text, "logits, _ = gate(x)", """logits, _ = gate(x)
            if logits.shape[-1] == 384:
                logits = logits.bfloat16().float()""")
    return change(text, "if not T.isfinite(scores[i * _VECTOR + j]):",
                  """if num_experts == 384:
                            scores[i * _VECTOR + j] = T.Cast(
                                T.float32, T.Cast(T.bfloat16, scores[i * _VECTOR + j])
                            )
                        if not T.isfinite(scores[i * _VECTOR + j]):""")


def compressor(text):
    for old in ("torch.float32 if ratio == 2 else torch.bfloat16",
                "torch.float32 if compress_ratio == 2 else torch.bfloat16",
                "torch.bfloat16 if self.compress_ratio == 1 else torch.float32"):
        text = change(text, old, "torch.float32")
    return change(text, 'out_dtype="bfloat16"', 'out_dtype="float32"')


def compression(text):
    text = change(text, "T.float32 if ratio == 2 else T.bfloat16", "T.float32")
    return change(text, "T.float32, T.Cast(T.bfloat16, pooled)", "T.float32, pooled")


def steering(text):
    # Both steering kernels are captured even for ordinary, unmarked
    # rows. Their sublayer writes must agree with the mHC inputs.
    text = change(text, "parts: T.Tensor((world, tokens, hidden), T.bfloat16)",
                  "parts: T.Tensor((world, tokens, hidden), T.float32)")
    text = change(text, "pv = T.alloc_local((world * vec,), T.bfloat16)",
                  "pv = T.alloc_local((world * vec,), T.float32)")
    text = change(text, "xs[v] = T.Cast(T.float32, T.Cast(T.bfloat16, xs[v]))",
                  "# Already summed in FP32.")
    before, write = text.split("def glp_steer_write_kernel(", 1)
    return before + "def glp_steer_write_kernel(" + change(write, "T.bfloat16", "T.float32")


def steering_inputs(text):
    text = change(text, "parts.dtype != torch.bfloat16", "parts.dtype != torch.float32")
    return change(text, "BF16 writes with a mark per row", "FP32 writes with a mark per row")


def mhc(text):
    # X is the completed sublayer output. Keep it wide until the post FMA
    # writes each BF16 residual stream. C holds the incoming collapse and
    # must keep exactly the same precision as the matching square sum.
    for old in ("X: T.Tensor((world, M, H), T.bfloat16)",
                "X: T.Tensor((world, M, hidden_size), T.bfloat16)",
                "X: T.StridedTensor((world, M, hidden_size), (x_stride0, hidden_size, 1), T.bfloat16)",
                "x: T.Tensor((M, hidden_size), T.bfloat16)",
                "C: T.Tensor((M, H), T.bfloat16)",
                "C: T.Tensor((M, hidden_size), T.bfloat16)",
                "xv = T.alloc_local((COLS,), T.bfloat16)",
                "xp = T.alloc_local((world * COLS,), T.bfloat16)",
                "xp = T.alloc_local((world * VEC,), T.bfloat16)",
                "cv = T.alloc_local((steps * VEC,), T.bfloat16)"):
        text = change(text, old, old.replace("T.bfloat16", "T.float32"))
    text = change(text, "xv[v] = T.Cast(T.bfloat16, av[v])", "xv[v] = av[v]")
    text = change(text, "cv[vi * VEC + v] = T.Cast(T.bfloat16, acc)", "cv[vi * VEC + v] = acc")
    text = change(text, "for v in T.unroll(COLS):\n            nv[v] = T.Cast(T.bfloat16, col[v])",
                  "# Keep the full collapse for normalization.")
    text = change(text, "C[token, h0 + c0 + v] = nv[v]", "C[token, h0 + c0 + v] = col[v]")
    text = change(text, "red[0] += T.Cast(T.float32, nv[v]) * T.Cast(T.float32, nv[v])",
                  "red[0] += col[v] * col[v]")
    # Separate the wide load from the normalized BF16 output read by MXFP8.
    project, rest = text.split("def finalize(", 1)
    norm, post = rest.split("def post_streams(", 1)
    norm, n = re.subn(r"(?m)^( +)xv = T.alloc_local\(\(VEC,\), T.bfloat16\)",
                      r"\1cv = T.alloc_local((VEC,), T.float32)\n\1xv = T.alloc_local((VEC,), T.bfloat16)",
                      norm)
    require(n == 3, "missing mHC normalization variant")
    norm = change(norm, "xv[v] = C[pid, chunk * VEC + v]", "cv[v] = C[pid, chunk * VEC + v]")
    norm = change(norm, "T.Cast(T.float32, xv[v])\n", "T.Cast(T.float32, cv[v])\n")
    post = change(post, "xv = T.alloc_local((VEC,), T.bfloat16)",
                  "xv = T.alloc_local((VEC,), T.float32)")
    text = project + "def finalize(" + norm + "def post_streams(" + post
    text = change(text, "((tokens, hidden), torch.bfloat16)", "((tokens, hidden), torch.float32)")
    text = change(text, "splits = hidden // BLOCK_H\n    use_async", """x = x.float()
    splits = hidden // BLOCK_H
    use_async""")
    return change(text, "world = int(x.shape[0]) if x.ndim == 3 else 1",
                  "x = x.float()\n    world = int(x.shape[0]) if x.ndim == 3 else 1")


def keep_sum(value):
    # The vLLM custom op still writes its normal BF16 return slot. Preserve
    # the complete FP32 value in this synchronous call until the layer returns.
    slot = getattr(_state, "slot", None)
    require(slot is not None and not slot, "missing or repeated MoE handoff")
    slot.append(value)


def carry_moe(layer):
    original = layer.forward

    def forward(self, hidden_states, *args, **kwargs):
        if self.n_routed_experts != 384 or not hidden_states.numel():
            return original(self, hidden_states, *args, **kwargs)
        require(getattr(_state, "slot", None) is None, "nested target MoE")
        _state.slot = []
        try:
            ordinary = original(self, hidden_states, *args, **kwargs)
            require(len(_state.slot) == 1, "no complete target MoE sum")
            result, = _state.slot
            require(result.shape == ordinary.shape and str(result.dtype) == "torch.float32",
                    f"MoE sum {result.shape} vs {ordinary.shape}, {result.dtype}")
            return result
        finally:
            _state.slot = None

    layer.forward = forward


def experts(text):
    text = change(text, "layer.__init__ = construct", """layer.__init__ = construct
    from spark_five import carry_moe
    carry_moe(layer)""")
    text = change(text, "result = group.all_reduce(total)", """result = group.all_reduce(total)
                from spark_five import keep_sum
                keep_sum(result)""")
    text = change(text, "local = sp.local_slice(group.all_reduce(partial).bfloat16())",
                  """from spark_five import keep_sum
    local = sp.local_slice(group.all_reduce(partial))""")
    text = change(text, "return local\n", "keep_sum(local)\n        return local.bfloat16()\n")
    return change(text, "    return parts\n", "    keep_sum(parts)\n    return parts.bfloat16()\n")


def attention(text):
    return change(text,
        "self.weights_proj.quant_method = TileLangScaledLinearMethod(",
        "self.weights_proj.out_dtype = torch.float32\n        self.weights_proj.quant_method = TileLangScaledLinearMethod(")


def indexer(text, wide):
    # Reuse the shipped generic E2M1 dot and its guarded KV loads. The
    # fast paths and the integer radix selector have BF16-only interfaces.
    begin = text.index("def indexer_score_v41(")
    end = text.index("def _build_score_blockmax_header", begin)
    score = text[begin:end]
    a = score.index("    fast_vec128 = (")
    b = score.index("    if not candidates and fast_vec128", a)
    score = score[:a] + "    fast_vec128 = False\n" + score[b:]
    score = change(score, "Scores: T.Tensor([rows, width], T.bfloat16)",
                   "Scores: T.Tensor([rows, width], T.float32)")
    a = score.index("                if use_vec128 and candidates:", score.index("# The published rounding stages:"))
    b = score.index("                    T.fill(total, 0)", a)
    c = score.index("\n    fast_vec128 = False", b)
    score = score[:a] + "\n".join(line[4:] for line in score[b:c].split("\n")) + score[c:]
    if wide:
        score = change(score, "Weights: T.Tensor([rows, heads], T.bfloat16)",
                       "Weights: T.Tensor([rows, heads], T.float32)")
        score = change(score, "T.cast(T.cast(acc[p, h], T.bfloat16), accum_dtype)", "acc[p, h]")
        score = change(score, "T.cast(T.fmul(dot, W_shared[h]), T.bfloat16)", "T.fmul(dot, W_shared[h])")
        score = change(score, "T.cast(total[p], T.bfloat16)", "total[p]")
    else:
        score = change(score, "T.cast(total[p], T.bfloat16)",
                       "T.cast(T.cast(total[p], T.bfloat16), T.float32)")
    score = change(score, "-T.infinity(T.bfloat16)", "-T.infinity(T.float32)")
    out = text[:begin] + score + text[end:]
    return out + "\nfrom spark_five_rank import FullPlan as IndexerV41Plan\n"


def projection(text):
    # The WO-B monitor must wrap the already-edited attention source.
    text = change(text, "reduced = get_tp_group().all_reduce(out).bfloat16()",
                  "reduced = get_tp_group().all_reduce(out)")
    return change(text, "spec = importlib.machinery.PathFinder.find_spec(fullname, path)",
                  """from spark_five import Modules
        spec = next(f for f in sys.meta_path if isinstance(f, Modules)).find_spec(fullname, path)""")


def edits(arm):
    require(arm in ARMS, f"unknown arm {arm!r}")
    ops = {
        "tilelang/indexer.py": lambda s: indexer(s, arm == "after"),
        "tilelang/attention.py": lambda s: change(s, "scratch=scratch,\n        )\n\n    def ",
                                                  "scratch=scratch, score_width=score_width,\n        )\n\n    def "),
    }
    if arm == "before":
        ops["tilelang/router.py"] = router
    if arm == "after":
        ops.update({
            "model/glp.py": steering_inputs,
            "tilelang/glp.py": steering,
            "model/attention.py": attention,
            "model/compressor.py": compressor,
            "tilelang/compress.py": compression,
            "tilelang/mhc.py": mhc,
            "model/model.py": lambda s: change(s, "fuse_engram_post = (", "fuse_engram_post = False and ("),
            "spark_tp4_sums.py": experts,
            "spark_projection_check.py": projection,
        })
    return ops


def render(root, arm):
    for name, edit in edits(arm).items():
        target = root / name if "/" in name else Path(__file__).with_name(name)
        data = target.read_bytes()
        require(hashlib.sha256(data).hexdigest() == PINS[name], f"unexpected source {name}")
        src = edit(data.decode())
        require(src != data.decode(), f"no change to {name}")
        compile(src, name, "exec")
        yield name, src


def source_key(sources):
    # prepare.py hashes the installed package and SPARK_DS41F_* settings.
    # Our temporary module tree is outside that package. Include its
    # actual contents (and the Python hooks), never temporary path names.
    h = hashlib.sha256()
    for name in sorted(sources):
        h.update(name.encode() + b"\0" + sources[name].encode() + b"\0")
    for name in ("spark_five.py", "spark_five_rank.py", "spark_projection_check.py", "spark_tp4_sums.py"):
        h.update(name.encode() + b"\0" + Path(__file__).with_name(name).read_bytes() + b"\0")
    return h.hexdigest()


class Modules:
    def __init__(self, paths):
        self.paths = paths

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.paths:
            return importlib.util.spec_from_file_location(fullname, self.paths[fullname])


def install():
    if any(isinstance(item, Modules) for item in sys.meta_path):
        return
    arm = os.environ["SPARK_DS41F_RIPAL_ROUND"]
    root = Path(__file__).parent / "spark_ds41"
    # The image's root filesystem is ephemeral. Each interpreter gets
    # independent real filenames for the TileLang source inspector.
    base = Path(tempfile.mkdtemp(prefix="ripal-round-"))
    paths = {}
    sources = dict(render(root, arm))
    key = source_key(sources)
    os.environ["SPARK_DS41F_RIPAL_ROUND_SOURCES"] = key
    for name, src in sources.items():
        module = ("spark_ds41." if "/" in name else "") + name[:-3].replace("/", ".")
        require(module not in sys.modules, f"already loaded {module}")
        file = base / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(src)
        paths[module] = file
    sys.meta_path.insert(0, Modules(paths))
    import spark_tp4_sums
    spark_tp4_sums.install("111" if arm == "after" else "000")
    print(f"RIPAL_FIVE arm={arm} modules={len(paths)} source={key[:16]}", flush=True)

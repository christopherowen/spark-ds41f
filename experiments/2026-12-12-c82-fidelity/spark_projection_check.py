"""Isolate WO-B rounding for TP4 across both prefill schedules. Release testing only."""
import copy
import importlib.abc
import importlib.machinery
import sys

MODULE = "spark_ds41.tilelang.attention"


def widen(call):
    fn, args, kwargs = call
    return fn, args, dict(kwargs, out_dtype="float32")


def attach(module):
    from spark_ds41.tilelang import wo, linear, prepare
    from vllm.distributed import get_tp_group

    torch = module.torch
    layer = module.DeepseekV41TileLangAttention
    declare = wo.TileLangWOProjection.declare_kernels
    project = layer._o_proj

    def prepare_projection(self):
        declare(self)
        n, k = self.b.weight.shape
        if (n, k) != (5120, 2048):
            raise ValueError(f"expected a TP4 WO-B shard, got {n} x {k}")
        original = linear._block32_kernels(n, k)
        if set(original) != {"decode", "prefill"}:
            raise ValueError(f"unexpected WO-B kernel set {sorted(original)}")
        calls = dict(prefill=widen(original["prefill"]),
                     decode={n: widen(call) for n, call in original["decode"].items()})

        def bind():
            self.precise = copy.copy(self)
            self.precise.b = copy.copy(self.b)
            for name, kernel in linear._launch(calls).items():
                setattr(self.precise.b, "tilelang_" + name, kernel)

        prepare.declare(lambda: linear._calls(calls), bind=bind)

    counts = {}

    def wide(self, o, sp_rows=None):
        loop = getattr(self, "_dsv41_loop_runtime", None)
        active = loop is not None and loop.step_active
        mode = "loop" if active else ("sp-fp32" if sp_rows is not None else "fp32")
        if self.layer_id == 0 and not torch.cuda.is_current_stream_capturing():
            item = (mode, len(o))
            if item not in counts:
                counts[item] = True
                print(f"WO_ROUNDING rows={len(o)} mode={mode}", flush=True)
        if active:
            return project(self, o, sp_rows)
        out = torch.empty((len(o), self.hidden_size), dtype=torch.float32, device=o.device)
        self._wo_projection_weights.precise(o, out)
        reduced = get_tp_group().all_reduce(out).bfloat16()
        if sp_rows is None:
            return reduced
        # The control uses exactly the same WO-B kernel and collective
        # for both schedules. Return only this rank's prefill rows. If
        # the caller combines rank contributions in the following mHC,
        # the complete sum occupies one slot and the others contribute zero.
        local = sp_rows.local_slice(reduced)
        if not sp_rows.unreduced:
            return local
        parts = local.new_zeros((sp_rows.world_size, *local.shape))
        parts[0].copy_(local)
        return parts

    wo.TileLangWOProjection.declare_kernels = prepare_projection
    layer._o_proj = wide


class Monitor(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        loader = spec.loader
        original = loader.exec_module

        def load(module):
            original(module)
            attach(module)

        loader.exec_module = load
        return spec


def install():
    if MODULE in sys.modules:
        raise RuntimeError("projection check must load before the attention layer")
    if not any(isinstance(item, Monitor) for item in sys.meta_path):
        sys.meta_path.insert(0, Monitor())

"""TP4 release probe. Compare prefill row checksums at decoder sublayer boundaries.

Only the diagnostic profile imports this module. No token IDs, activation
values, or checksums leave the process. A match is a screening result.
The reductions may perturb the timing of the event being investigated.
"""
import functools
import importlib.abc
import importlib.machinery
import json
import sys

MODULE = "spark_ds41.model.model"
SIZE = 2560


def attach(module):
    import numpy as np
    import torch

    layer = module.DeepseekV4DecoderLayer
    attention = module.DeepseekV4Attention
    run_layer, run_attention = layer.forward, attention.forward
    current = None
    references = {}
    trial = 0

    def observe(label, tensor, *, packed=False):
        if not isinstance(tensor, torch.Tensor):
            tensor = tensor.packed
            packed = True
        start = current["start"]
        # A rank-order exchange can leave the four partials stacked first.
        if packed:
            tensor = tensor.flatten(0, 1)
        n = len(tensor)
        bits = tensor.contiguous().view(torch.int32).view(n, -1)
        sums = bits.sum(dim=1, dtype=torch.int32)
        if packed:
            sums = sums.view(4, -1).sum(dim=0, dtype=torch.int32)
        current["trace"].append((current["layer"], label, start, sums))

    def finish():
        nonlocal trial
        trial += 1
        trace = current["trace"]
        # One synchronization after all decoder layers. No host reads in
        # attention, projection, or expert dispatch.
        data = torch.cat([current["key"], *(s for _, _, _, s in trace)]).cpu().numpy()
        key, rows = int(data[0]), data[1:]
        if key not in references:
            references[key] = (trial, rows.copy())
        reference, expected = references[key]
        changed = []
        offset = 0
        for index, name, start, sums in trace:
            end = offset + len(sums)
            delta = np.flatnonzero(rows[offset:end] != expected[offset:end])
            if len(delta):
                changed.append([index, name, start + int(delta[0]), len(delta)])
            offset = end
        print("PREFILL_TRACE " + json.dumps(dict(
            trial=trial, reference=reference, samples=len(trace),
            changed=len(changed), first=changed[:6])), flush=True)

    @functools.wraps(run_attention)
    def attention_forward(self, positions, hidden_states, *args, **kwargs):
        if current is None:
            return run_attention(self, positions, hidden_states, *args, **kwargs)
        observe("attention_in", hidden_states)
        x = run_attention(self, positions, hidden_states, *args, **kwargs)
        observe("attention_out", x, packed=x.ndim == 3 and x.shape[0] == 4)
        return x

    @functools.wraps(run_layer)
    def layer_forward(self, x, positions, input_ids, *args, **kwargs):
        nonlocal current
        index = kwargs.get("layer_idx")
        if index == 0:
            current = None
            if (positions.numel() == SIZE and input_ids is not None
                    and positions.is_cuda and not torch.cuda.is_current_stream_capturing()):
                current = dict(trace=[], key=input_ids.sum(dtype=torch.int32).view(1))
        if current is None or index is None:
            return run_layer(self, x, positions, input_ids, *args, **kwargs)
        current.update(layer=index, start=getattr(kwargs.get("sp_rows"), "start", 0))
        result = run_layer(self, x, positions, input_ids, *args, **kwargs)
        if result[0] is not None:
            observe("residual", result[1])
            observe("experts", result[0])
        if index == 39:
            finish()
            current = None
        return result

    layer.forward = layer_forward
    attention.forward = attention_forward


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
        raise RuntimeError("prefill monitor must load before the model")
    if not any(isinstance(item, Monitor) for item in sys.meta_path):
        sys.meta_path.insert(0, Monitor())

"""Screen only: writes both readings of the detector for every sampled row. Mounted over ``spark_ds41/sampling/gpu_sink.py``;
the branch's own file is mounted at ``/bos/gpu_sink.py`` and runs here unchanged. One line a step and request in
``/control/rows.jsonl``: the request's state slot, whether it decodes, the step's tokens (row r reads token r of a decoding
request, the last prompt token otherwise), and each row's |column|, BOS cosine and flag."""
import json as _json

_SOURCE = "/bos/gpu_sink.py"
exec(compile(open(_SOURCE).read(), _SOURCE, "exec"))
_flags, _apply = SinkSampler.flags, SinkSampler.apply  # noqa: F821
_out = open("/control/rows.jsonl", "a", buffering=1)


def flags(self, *args, sample_hidden_states=None, bos_hidden=None, **kw):
    out = _flags(self, *args, sample_hidden_states=sample_hidden_states, bos_hidden=bos_hidden, **kw)
    self.probe = None
    if not self.warming and sample_hidden_states is not None and bos_hidden is not None:
        h = sample_hidden_states.float()
        self.probe = (self.row_values.clone(), h @ bos_hidden.float() / h.norm(dim=1).clamp_min(1e-12), out.clone())
    return out


def apply(self, sampled, num_sampled, num_rejected, cu_num_logits, idx_mapping, decoding, flags, drafts, *args, **kw):
    n = num_sampled.clone()
    out = _apply(self, sampled, num_sampled, num_rejected, cu_num_logits, idx_mapping, decoding, flags, drafts, *args, **kw)
    if getattr(self, "probe", None) is not None:
        values, cos, flagged = (t.tolist() for t in self.probe)
        cu, tokens, counts = cu_num_logits.tolist(), out.tokens.tolist(), out.num_tokens.tolist()
        slots, dec, events = idx_mapping.tolist(), decoding.tolist(), out.events.tolist()
        for i, k in enumerate(n.tolist()):
            a, b = cu[i], min(cu[i + 1], cu[i] + k)
            _out.write(_json.dumps({"slot": slots[i], "dec": int(dec[i] != 0), "outcome": events[i][0], "tokens": tokens[i][: counts[i]],
                                    "value": [round(v) for v in values[a:b]], "cos": [round(c, 4) for c in cos[a:b]], "flag": flagged[a:b]}) + "\n")
    return out


SinkSampler.flags, SinkSampler.apply = flags, apply  # noqa: F821

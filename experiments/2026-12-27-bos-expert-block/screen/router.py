"""Screen only: this branch's router with a live block list and a route recorder.

Mounted over ``spark_ds41/tilelang/router.py``; the branch's own file is mounted at ``/bos/router.py`` and runs here
unchanged. Every target layer gets the BOS variant with an empty block list, so nothing changes until a command does.
``/control/cmd.json`` holds one command, ``{"id": n, ...}``; the answer goes to ``/control/ack-<n>.json``:

- ``block``: ``{layer: [experts]}``, the BOS-only experts from now on (all others are released); with ``rows``, only those
  rows of a pass (positions, when nothing is cached) are kept off them: every other row is routed exactly as a BOS is,
  by the checkpoint's own bias;
- ``read``: the routes of the last forward, per layer: the BOS row's, the last row's, and every other row's counts.

Send commands only while no request runs.
"""
_SOURCE = "/bos/router.py"
exec(compile(open(_SOURCE).read(), _SOURCE, "exec"))

import json as _json  # noqa: E402
import os as _os  # noqa: E402
import threading as _threading  # noqa: E402
import time as _time  # noqa: E402
import traceback as _traceback  # noqa: E402

_CONTROL = "/control"
_ROWS = 32816
_UNSET = -2
_routers: list = []
_state: dict = {}
_init = TileLangGateRouter.__init__  # noqa: F821
_route = TileLangGateRouter._compute_routing  # noqa: F821


def _screen_init(self, *args, **kwargs):
    target = kwargs.get("bias_vl") is not None and kwargs.get("image_sentinel_lo", 0) > 0
    if target:
        kwargs["bos_only_experts"] = ()
    _init(self, *args, **kwargs)
    self.screen_layer = None
    if target:
        self.screen_layer = len(_routers)
        _routers.append(self)
        if self.screen_layer == 0:
            _threading.Thread(target=_serve, daemon=True).start()


def _screen_route(self, hidden_states, router_logits, indices_type, *, input_ids=None, sp_rows=None):
    seen = input_ids
    if self.screen_layer is not None and input_ids is not None:
        if "own" not in _state:
            assert not torch.cuda.is_current_stream_capturing()  # noqa: F821
            _state["own"] = torch.zeros(_ROWS, dtype=torch.bool, device=input_ids.device)  # noqa: F821
        seen = input_ids.masked_fill(_state["own"][: input_ids.shape[0]], 0)
    weights, ids = _route(self, hidden_states, router_logits, indices_type, input_ids=seen, sp_rows=sp_rows)
    layer = self.screen_layer
    if layer is not None and input_ids is not None:
        if "routes" not in _state:
            assert not torch.cuda.is_current_stream_capturing()  # noqa: F821
            _state["routes"] = torch.full((64, _ROWS, self.top_k), _UNSET, dtype=torch.int16, device=ids.device)  # noqa: F821
            _state["ids"] = torch.full((64, _ROWS), _UNSET, dtype=torch.int32, device=ids.device)  # noqa: F821
        rows = ids.shape[0]
        # Fixed buffers, so a captured graph records its replays here too.
        _state["routes"][layer, :rows].copy_(ids)
        _state["ids"][layer, :rows].copy_(input_ids[:rows])
    return weights, ids


def _block(blocked: dict, rows: list | None = None) -> dict:
    if "own" in _state:
        _state["own"].fill_(rows is not None)
        if rows:
            _state["own"][list(rows)] = False
    for layer, router in enumerate(_routers):
        text = router.text_bias()
        text.copy_(router.e_score_correction_bias.data)
        experts = blocked.get(str(layer), [])
        if experts:
            text[list(experts)] = -torch.inf  # noqa: F821
    return {"layers": len(_routers), "blocked": sum(len(v) for v in blocked.values())}


def _read() -> dict:
    out = {}
    for layer in range(len(_routers)):
        routes, ids = _state["routes"][layer], _state["ids"][layer]
        rows = (routes[:, 0] >= 0).nonzero().flatten()
        picked, tokens = routes[rows].long(), ids[rows]
        bos = tokens == 0
        rest = picked[~bos][:-1]
        out[layer] = {
            "rows": int(rows.numel()),
            "bos": picked[bos][0].tolist() if bool(bos.any()) else None,
            "last": picked[-1].tolist() if rows.numel() else None,
            "last_id": int(tokens[-1]) if rows.numel() else None,
            "counts": torch.bincount(rest.flatten(), minlength=384).tolist() if rest.numel() else None,  # noqa: F821
        }
    _state["routes"].fill_(_UNSET)
    _state["ids"].fill_(_UNSET)
    return out


def _serve() -> None:
    done = None
    while True:
        _time.sleep(0.02)
        try:
            command = _json.load(open(f"{_CONTROL}/cmd.json"))
        except (OSError, ValueError):
            continue
        if command["id"] == done:
            continue
        done = command["id"]
        try:
            with torch.inference_mode():  # noqa: F821
                torch.cuda.synchronize()  # noqa: F821
                result = _block(command["block"], command.get("rows")) if "block" in command else _read()
                torch.cuda.synchronize()  # noqa: F821
        except Exception:
            result = {"error": _traceback.format_exc()}
        path = f"{_CONTROL}/ack-{done}.json"
        with open(path + ".tmp", "w") as f:
            _json.dump(result, f)
        _os.replace(path + ".tmp", path)


TileLangGateRouter.__init__ = _screen_init  # noqa: F821
TileLangGateRouter._compute_routing = _screen_route  # noqa: F821

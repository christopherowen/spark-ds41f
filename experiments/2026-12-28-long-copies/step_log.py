"""Measurement only: the rows, drafts and price of every step, and every main layer's routes.

/cache/step-log/mode names the recording. Records are pickles, one after the other, in /cache/step-log/<mode>.pkl:
    ("plan", time, requests' slots, scheduled drafts, other rows, draft budget, cutoff, pure decode, fitted price, the fit's sums)
    ("source", time, requests' slots, [where the copy starts, drafts offered, drafts after that], drafts, tokens of each)
    ("layer", time, view, "decode" or "prompt", routes [rows, 6] or for more than ROWS rows the experts used, the missing ones)
"""
import pickle
import time

import numpy as np

DIR = "/cache/step-log"
ROWS = 4096
try:
    MODE = open(f"{DIR}/mode").read().strip()
except OSError:
    MODE = ""
_file = None


def _write(record) -> None:
    global _file
    if _file is None:
        _file = open(f"{DIR}/{MODE}.pkl", "ab", buffering=1 << 20)
    pickle.dump(record, _file, protocol=5)


def plan(manager, slots, scheduled, others, budget, pure) -> None:
    if not MODE:
        return
    online = manager._online_cost
    _write(("plan", time.perf_counter(), np.array(slots), np.array(scheduled), np.array(others), int(budget),
            float(manager._step_cutoff), bool(pure), online.row_cost(len(scheduled)), list(online._stats.get(len(scheduled), ()))))
    _file.flush()


def source(slots, states, chosen, drafts) -> None:
    if MODE:
        slots = slots.tolist()
        lengths = states.total_len.gpu.tolist()
        tokens = [states.all_token_ids.gpu[i, : lengths[i]].cpu().numpy().astype(np.int32) for i in slots]
        _write(("source", time.perf_counter(), np.array(slots), chosen.cpu().numpy(), drafts.cpu().numpy().astype(np.int32), tokens))


def layer(view, kind, routes) -> None:
    if not MODE or view.nowait_decode:
        return
    used = np.unique(routes[(routes >= 0) & (routes < view.num_experts)])
    kept = routes if len(routes) <= ROWS else used
    _write(("layer", time.perf_counter(), view.view_id, kind, np.array(kept, dtype=np.int16),
            used[view.expert_to_slot_np[used] < 0].astype(np.int16)))

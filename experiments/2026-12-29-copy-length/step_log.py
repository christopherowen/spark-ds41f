"""Measurement only: at every step what is in the slots, what the step uses, and what was drafted. The same in all arms, well under 1 ms a step.

/cache/step-log/mode names the recording, /cache/step-log/<mode>.pkl holds pickles, one after the other:
    ("step", time of layer 0, time of layer 39, rows, whether it runs as a prompt, used, held)
        used, held: [40, 384] bits (np.packbits). Which experts the step's rows go to, and which were in memory when their layer asked.
    ("plan", time, requests' slots, their tokens so far, drafts offered, draft rows admitted, survival below which a row is dead)
Times are time.perf_counter(), one clock for the engine and the client on the same node.
"""
import functools
import pickle
import time

import numpy as np

DIR = "/cache/step-log"
LAYERS, EXPERTS = 40, 384
try:
    MODE = open(f"{DIR}/mode").read().strip()
except OSError:
    MODE = ""
_file = None
_used, _held = np.zeros((LAYERS, EXPERTS), bool), np.zeros((LAYERS, EXPERTS), bool)
_step = [0.0, 0.0, 0, False]
_last = -1


def _write(record) -> None:
    global _file
    if _file is None:
        _file = open(f"{DIR}/{MODE}.pkl", "wb", buffering=1 << 20)
    pickle.dump(record, _file, protocol=5)


def _finish() -> None:
    if _last >= 0:
        _write(("step", *_step, np.packbits(_used), np.packbits(_held)))
        _used[:] = False
        _held[:] = False


def layer(pool, view_id: int, ids: np.ndarray, prompt: bool) -> None:
    """One layer has its routes; nothing of what it misses has a slot yet."""
    global _last
    if view_id >= LAYERS:
        return
    now = time.perf_counter()
    if view_id <= _last:
        _finish()
        _last = -1
    if _last < 0:
        _step[:] = [now, now, 0, False]
    _last = view_id
    _step[1], _step[2], _step[3] = now, max(_step[2], int((ids[:, 0] >= 0).sum())), _step[3] or prompt
    _used[view_id, ids[ids >= 0]] = True
    np.greater_equal(pool.views[view_id].expert_to_slot_np[:EXPERTS], 0, out=_held[view_id])


def on_pool(pool_class) -> None:
    count = pool_class.update_pair_gain

    @functools.wraps(count)
    def update_pair_gain(self, view_id, ids, *, weigh=True):
        if MODE:
            layer(self, view_id, ids, not weigh)
        return count(self, view_id, ids, weigh=weigh)

    pool_class.update_pair_gain = update_pair_gain


def on_plan(manager_class) -> None:
    plan = manager_class.get_num_tokens

    @functools.wraps(plan)
    def get_num_tokens(self, num_tokens_per_req, draft_tokens, slots=None):
        total = plan(self, num_tokens_per_req, draft_tokens, slots)
        if MODE and slots is not None:
            at = np.array(slots)
            _write(("plan", time.perf_counter(), at, np.array(self.req_states.num_computed_tokens_np[at]), np.array(draft_tokens),
                    int(self._batch_budget[2]), float(self._step_cutoff)))
            _file.flush()
        return total

    manager_class.get_num_tokens = get_num_tokens

"""Measurement only: what the drafter and the copy offer at every step, and what the model made of it.

While the file /cache/drafts/on exists, one pickle after the other in /cache/drafts/drafts.pkl:
    ("judged", time, slots, tokens each request got in this step, its drafts that were verified)
    ("offered", time, slots, lengths, the copy's choice [source, drafts offered, drafts after those], its estimate, the drafter's drafts and chances, the drafts
              and chances that go on to the budget, and each request's tokens since the last record: (first position, tokens))
A slot of -1 has no request. The copies to the host make each step a little longer, so no time of such a run is a result.
"""
import os
import pickle
import time

import numpy as np

DIR = "/cache/drafts"
_file = None
_lengths: dict[int, int] = {}


def _on() -> bool:
    return os.path.exists(f"{DIR}/on")


def _write(record) -> None:
    global _file
    if _file is None:
        _file = open(f"{DIR}/drafts.pkl", "ab", buffering=1 << 20)
    pickle.dump(record, _file, protocol=5)
    _file.flush()


def judged(slots, num_sampled, verified) -> None:
    if _on():
        _write(("judged", time.perf_counter(), slots.cpu().numpy(), num_sampled.cpu().numpy(), verified.cpu().numpy()))


def offered(slots, states, chosen, estimates, own_drafts, own_chances, drafts, chances) -> None:
    if not _on():
        _lengths.clear()
        return
    at = slots.cpu().numpy()
    lengths = states.total_len.gpu.cpu().numpy()[at]
    tokens = []
    for slot, length in zip(at.tolist(), lengths.tolist()):
        if slot < 0:
            tokens.append((0, None))
            continue
        first = _lengths.get(slot, 0)
        if not 0 <= length - first <= 64:  # another request took the slot
            first = 0
        tokens.append((first, states.all_token_ids.gpu[slot, first:length].cpu().numpy().astype(np.int32)))
        _lengths[slot] = length
    arrays = [t.cpu().numpy() for t in (chosen, estimates, own_drafts, own_chances, drafts, chances)]
    _write(("offered", time.perf_counter(), at, lengths, *arrays, tokens))

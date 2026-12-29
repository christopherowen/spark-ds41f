"""The recorder of drafts writes only while its file is there, and its records give the text back."""
import pickle
from types import SimpleNamespace

import numpy as np
import torch

from spark_ds41.sampling import record_drafts


def test_records_give_the_text_back(tmp_path, monkeypatch):
    monkeypatch.setattr(record_drafts, "DIR", str(tmp_path))
    monkeypatch.setattr(record_drafts, "_file", None)
    record_drafts._lengths.clear()
    text = torch.arange(400, dtype=torch.int32).reshape(2, 200)
    lengths = torch.tensor([150, 40], dtype=torch.int32)
    states = SimpleNamespace(total_len=SimpleNamespace(gpu=lengths), all_token_ids=SimpleNamespace(gpu=text))
    slots = torch.tensor([1, 0, -1])
    n = len(slots)

    def step():
        record_drafts.judged(slots, torch.ones(n, dtype=torch.int32), torch.zeros(n, dtype=torch.int32))
        record_drafts.offered(slots, states, torch.zeros(n, 3), torch.zeros(n), torch.zeros(n, 7), torch.zeros(n, 7), torch.zeros(n, 15), torch.zeros(n, 15))

    step()
    assert not list(tmp_path.iterdir())
    (tmp_path / "on").touch()
    step()
    lengths += torch.tensor([16, 1])
    step()
    lengths[1] = 5  # a new request in the slot
    step()
    (tmp_path / "on").unlink()
    step()
    records = []
    with open(tmp_path / "drafts.pkl", "rb") as f:
        while True:
            try:
                records.append(pickle.load(f))
            except EOFError:
                break
    assert [r[0] for r in records] == ["judged", "offered"] * 3
    offered = [r for r in records if r[0] == "offered"]
    assert [[first for first, _ in r[-1]] for r in offered] == [[0, 0, 0], [40, 150, 0], [0, 166, 0]]
    assert np.array_equal(np.concatenate([r[-1][1][1] for r in offered]), text[0, :166].numpy())
    assert offered[2][-1][0][1].tolist() == text[1, :5].tolist() and offered[0][-1][2][1] is None

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest


@pytest.fixture(params=["pinned", "device"])
def slot_memory(request, monkeypatch):
    """Run a test with its expert slots in each kind of memory."""
    from spark_ds41.expert_slots import GlobalExpertSlotPool

    defaults = GlobalExpertSlotPool.__init__.__kwdefaults__
    monkeypatch.setitem(defaults, "slot_memory", request.param)
    return request.param

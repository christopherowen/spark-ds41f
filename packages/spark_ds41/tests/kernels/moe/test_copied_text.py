# SPDX-License-Identifier: Apache-2.0
"""The experts that copied text will use, named from where it was first."""
from __future__ import annotations

import collections
from types import SimpleNamespace

import numpy as np
import torch

from spark_ds41.expert_slots import cache as slot_cache
from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
from spark_ds41.expert_slots.copied_text import TEXT_ROWS, TEXTS, CopiedText

LAYERS, TOPK = 4, 6


def _routes(rows: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 384, (LAYERS, rows, TOPK))


def _step(text, requests, routes, *, prompt=False, layers=range(LAYERS)):
    """``requests``: [(id, rows, first position)]; ``routes``: [layers, rows, top-k]."""
    ids, rows, starts = zip(*requests)
    text.begin_step(ids, np.array(rows), np.array(starts), np.full(len(ids), prompt))
    copying = text.find_copies(8)
    for layer in layers:
        text.keep(layer, routes[layer])
    return copying


def _note(text, slot: int, length: int, source: int, drafts: int) -> None:
    lengths = torch.zeros(8, dtype=torch.int32)
    lengths[slot] = length
    chosen = torch.tensor([[source, drafts, drafts]], dtype=torch.int32)
    text.note_sources(torch.tensor([slot]), lengths, chosen, {"a": slot})


def _begin_copy(text, rows: int) -> bool:
    text.begin_step(["a"], np.array([rows]), np.array([0]), np.array([False]))
    return text.find_copies(8)


def test_names_the_experts_of_this_step_and_the_next():
    """A prompt of 200 rows in two chunks; the answer copies it from row 50 on."""
    text, prompt = CopiedText(LAYERS), _routes(200)
    _step(text, [("a", 120, 0)], prompt[:, :120], prompt=True)
    # The decoder's layers run the last 30 rows only.
    text.begin_step(["a"], np.array([80]), np.array([120]), np.array([True]))
    for layer in range(LAYERS):
        text.keep(layer, prompt[layer, 120:] if layer < 2 else prompt[layer, -30:])
    _note(text, 3, 210, 51, 15)  # row 0 is the last token before the copy, at 50
    assert _begin_copy(text, 16)
    np.testing.assert_array_equal(np.sort(text.named(1, 0)[0]), np.unique(prompt[1, 50:66]))
    np.testing.assert_array_equal(np.sort(text.named(1, 1)[0]), np.unique(prompt[1, 66:82]))
    np.testing.assert_array_equal(np.sort(text.named(2, 0)[0]), np.unique(prompt[2, 50:66]))
    _note(text, 3, 210, 175, 15)
    assert _begin_copy(text, 16)
    np.testing.assert_array_equal(np.sort(text.named(3, 0)[0]), np.unique(prompt[3, 174:190]))


def test_names_that_are_seldom_right_are_left_out():
    """In layer 1 only the experts that two rows name come back."""
    text, prompt = CopiedText(LAYERS), _routes(400)
    prompt[1, :, 0] = np.arange(400) // 2 % 300  # two rows in a row, the others one each
    prompt[1, :, 1:] = 300 + (np.arange(400) % 16)[:, None] * 5 + np.arange(5)
    _step(text, [("a", 400, 0)], prompt, prompt=True)
    for at in range(0, 320, 16):
        _note(text, 0, 401, at + 1, 15)
        assert _begin_copy(text, 16)
        if at == 0:  # nothing learned yet: the experts that most rows name come first
            names, rows = np.unique(prompt[0, :16], return_counts=True)
            order = rows[np.searchsorted(names, text.named(0, 0)[0])]
            assert len(order) == len(names) and (np.diff(order) <= 0).all()
        used = prompt[:, at : at + 16].copy()
        used[1, :, 1:] = 383
        for layer in range(LAYERS):
            text.learn(layer, used[layer])
    assert set(text.named(0, 1)[0]) == set(prompt[0, 320:336].ravel())
    assert sorted(text.named(1, 1)[0]) == list(range(160, 168))


def test_the_chance_of_a_read_is_learned_from_the_names_without_a_slot():
    """The names in a slot are always right and those without one never. So all are right
    often enough to keep their slots, but no missing one is worth a read any more. In layer 2
    some are read for the next step, and are right. They count there as names without a slot."""
    text, prompt = CopiedText(LAYERS), _routes(400)
    _step(text, [("a", 400, 0)], prompt, prompt=True)
    slots = np.where(np.arange(384) % 4 == 0, -1, 0)
    early: list[int] = []
    for step in range(30):
        _note(text, 0, 401, step * 8 + 1, 15)
        assert _begin_copy(text, 16)
        now = slots.copy()
        now[early] = 0
        text.want(1, 0, slots, 0.25)
        text.want(2, 0, now, 0.25)
        wanted = dict(text.wanted)
        if step == 0:
            missing = [e for e in text._names(1, 0)[0].tolist() if e % 4 == 0]
            assert sorted(e for e, _ in wanted[1]) == missing
            chances = [chance for _, chance in wanted[1]]
            assert chances == sorted(chances, reverse=True)
        for layer in (1, 2):
            names = text._names(layer, 0)[0]
            text.learn(layer, names[(names % 4 != 0) | np.isin(names, early) & (layer == 2)])
        early = [e for e in text._names(2, 1)[0].tolist() if e % 4 == 0][:8]
        early = [e for e in early if e in prompt[2, step * 8 + 8 : step * 8 + 24]]
        text.read_for_next_step(2, early)
    names, rows = text._names(1, 0)
    assert not {e for e, _ in wanted.get(1, [])} & set(names[rows == 0].tolist())
    assert len(text.named(1, 0)[0]) == len(names)
    chance = text._away_right[:, 0] / text._away_asked[:, 0]
    assert chance[1] < 0.05 < 0.1 < chance[2]


def test_short_steps_drafted_steps_and_unknown_text_are_not_followed():
    text, prompt = CopiedText(LAYERS), _routes(100)
    _step(text, [("a", 100, 0)], prompt, prompt=True)
    _note(text, 0, 101, 40, 7)
    assert not _begin_copy(text, 8)
    _note(text, 0, 101, -1, 0)  # the drafter's own drafts
    assert not _begin_copy(text, 16)
    assert not _begin_copy(text, 16)  # no note since
    text.note_sources(
        torch.tensor([1]), torch.full((8,), 90, dtype=torch.int32),
        torch.tensor([[40, 15, 15]], dtype=torch.int32), {"b": 1},
    )
    text.begin_step(["b"], np.array([16]), np.array([0]), np.array([False]))
    assert not text.find_copies(8)


def test_answers_are_kept_where_their_positions_are_certain():
    """One request alone: at its length less one, a rejected row replaced by the next
    step's. Several answers in one step: not kept. Several prompts: each its own."""
    text, first, second = CopiedText(LAYERS), _routes(3, 1), _routes(2, 2)
    for length, routes in ((11, first), (12, second)):
        _note(text, 0, length, -1, 0)
        _step(text, [("a", routes.shape[1], 0)], routes)
    kept = text._texts["a"].get(0, 10, 3)
    np.testing.assert_array_equal(kept, np.concatenate([first[0, 0], second[0].ravel()]))
    _step(text, [("a", 2, 0), ("b", 2, 0)], _routes(4))
    assert "b" not in text._texts
    prompts = _routes(50, 3)
    _step(text, [("c", 20, 0), ("d", 30, 5)], prompts, prompt=True)
    np.testing.assert_array_equal(text._texts["d"].get(1, 5, 30), prompts[1, 20:].ravel())
    _step(text, [("e", 20, 0), ("f", 30, 0)], prompts[:, :40], prompt=True)
    assert "e" not in text._texts


def test_only_the_latest_rows_and_requests_are_kept():
    text = CopiedText(1)
    routes = np.arange(TEXT_ROWS + 10)[:, None] % 384
    _step(text, [("a", len(routes), 0)], routes[None], prompt=True, layers=[0])
    assert text._texts["a"].get(0, 0, 10).size == 0
    assert text._texts["a"].get(0, 5, 10).tolist() == [10, 11, 12, 13, 14]
    for i in range(TEXTS):
        _step(text, [(f"r{i}", 1, 0)], routes[None, :1], prompt=True, layers=[0])
    assert "a" not in text._texts and len(text._texts) == TEXTS


def test_the_pool_asks_for_the_nearest_layers_first_and_keeps_what_is_there():
    pool = object.__new__(GlobalExpertSlotPool)
    pool._mod, pool.bg_inflight_map, pool._n_target_views = None, {}, LAYERS
    pool.bg_demand_set = set()
    pool.pair_gain = np.ones((LAYERS, 384), dtype=np.float32)
    asked = collections.defaultdict(list)

    def view(layer):
        slots = np.full(384, -1, dtype=np.int32)

        def prefetch_async(_, *, ranked_with_probs, max_prefetch, target_step, **__):
            for e, chance in ranked_with_probs[:max_prefetch]:
                assert chance >= slot_cache.COPY_LEAST
                pool.bg_inflight_map[layer, e] = len(pool.bg_inflight_map)
                pool.bg_demand_set.add((layer, e))
                asked[layer].append((e, target_step))
            return min(max_prefetch, len(ranked_with_probs))

        return SimpleNamespace(expert_to_slot_np=slots, prefetch_async=prefetch_async)

    pool.views = [view(layer) for layer in range(LAYERS)]
    prompt = _routes(100)
    note = lambda source, drafts: pool.note_copy_sources(
        torch.tensor([0]), torch.full((8,), 120, dtype=torch.int32),
        torch.tensor([[source, drafts, drafts]], dtype=torch.int32), {"a": 0},
    )
    note(-1, 0)
    pool.copied.begin_step(["a"], np.array([100]), np.array([0]), np.array([True]))
    for layer in range(LAYERS):
        pool.hold_copied_text(layer)
        pool.keep_copied_text(layer, prompt[layer])
    assert not pool._copying and (pool.pair_gain == 1.0).all()

    note(21, 15)
    pool.copied.begin_step(["a"], np.array([16]), np.array([0]), np.array([False]))
    pool.hold_copied_text(0)
    pool.keep_copied_text(0, prompt[0, 20:36])
    now = [np.unique(prompt[layer, 20:36]) for layer in range(LAYERS)]
    later = [np.unique(prompt[layer, 36:52]) for layer in range(LAYERS)]
    np.testing.assert_array_equal(np.flatnonzero(pool.pair_gain[2] > 1), now[2])
    np.testing.assert_array_equal(np.flatnonzero(pool.pair_gain[0] > 1), later[0])
    # The chances of the names without a slot, by layer. All of them are named by one row.
    chance = lambda *of: pool.copied._away_right.__setitem__(
        slice(None), np.array(of)[:, None] * pool.copied._away_asked
    )

    def step(*of, there=()):
        note(21, 15)
        pool.copied.begin_step(["a"], np.array([16]), np.array([0]), np.array([False]))
        pool.bg_inflight_map.clear()
        pool.bg_demand_set.clear()
        asked.clear()
        chance(*of)
        for layer in range(LAYERS):
            pool.views[layer].expert_to_slot_np[:] = -1
        for layer, experts in there:
            pool.views[layer].expert_to_slot_np[experts] = 1
        pool.hold_copied_text(0)
        pool.keep_copied_text(0, prompt[0, 20:36])

    least = lambda waiting: slot_cache.COPY_LEAST + waiting * slot_cache.COPY_LEAST_WAITING
    # Three are missing in layer 1, all in the others, and all are asked for that are sure
    # enough for the number that waits already.
    step(0.0, 0.9, 0.7, 0.2, there=[(1, now[1][3:])])
    pool.read_copied_ahead(0, 40, None)
    assert sorted(asked[1]) == [(int(e), 41) for e in now[1][:3]]
    assert [at for _, at in asked[2]] == [42] * len(asked[2])
    assert least(3 + len(asked[2]) - 1) <= 0.7 < least(3 + len(asked[2]))
    assert set(asked) == {1, 2}
    # When the drive has caught up, more are asked for; none of a layer that has begun.
    first = len(asked[2])
    pool.bg_demand_set.clear()
    pool.read_copied_ahead(0, 40, None)
    assert least(len(asked[2]) - first - 1) <= 0.7 < least(len(asked[2]) - first)
    assert len({e for e, _ in asked[2]}) == len(asked[2])
    pool.bg_demand_set.clear()
    count = len(asked[2])
    pool.read_copied_ahead(2, 42, None)
    assert len(asked[2]) == count and not asked[3]
    # All of this step's are there: the next step's first layer.
    step(0.5, 0.9, 0.9, 0.9, there=[(layer, now[layer]) for layer in range(1, LAYERS)])
    pool.read_copied_ahead(1, 41, None)
    assert asked[0] and set(asked[0]) <= {(int(e), 44) for e in later[0]}
    assert {(0, e) for e, _ in asked[0]} == pool.copied._next_ahead


def test_steps_that_run_as_prompts_leave_the_weights_alone():
    """Requests that copy together make steps so wide that they run as prompts. Those do
    not weigh the experts anew, so a weight raised in each of them would end at infinity."""
    pool = object.__new__(GlobalExpertSlotPool)
    pool._n_target_views = LAYERS
    slots = np.zeros(384, dtype=np.int32)
    pool.views = [SimpleNamespace(expert_to_slot_np=slots)] * LAYERS
    pool.pair_gain = np.ones((LAYERS, 384), dtype=np.float32)
    prompt = _routes(100)

    def step(rows, source, drafts, *, prompt_step, weigh):
        pool.note_copy_sources(
            torch.tensor([0]), torch.full((8,), 120, dtype=torch.int32),
            torch.tensor([[source, drafts, drafts]], dtype=torch.int32), {"a": 0},
        )
        pool.copied.begin_step(["a"], np.array([rows]), np.array([0]), np.array([prompt_step]))
        for layer in range(LAYERS):
            pool.hold_copied_text(layer, weigh=weigh)
            pool.keep_copied_text(layer, prompt[layer, :rows])

    step(100, -1, 0, prompt_step=True, weigh=False)
    for _ in range(40):
        step(40, 21, 39, prompt_step=False, weigh=False)
        assert pool._copying  # its names are still counted
    assert (pool.pair_gain == 1.0).all()
    step(16, 21, 15, prompt_step=False, weigh=True)
    assert np.isfinite(pool.pair_gain).all() and pool.pair_gain.max() > 1.0

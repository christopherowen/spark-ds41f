"""Small CPU checks for all four independent arms and the CUDA fixture."""
import numpy as np
from screen import ARMS, WIDTH, layout, distribution


def test_cuda_fixture_exercises_zero_cut_and_wide_copies():
    stale = np.full((8, WIDTH), .95, dtype=np.float32)
    stale[::2] = .98
    widths = np.array([WIDTH, 5] * 4)
    conf = np.array([.95, .01, .95, .42, .95, .25, .95, .55], dtype=np.float32)
    current = np.repeat(conf[:, None], WIDTH, axis=1)
    for arm, (_, device) in ARMS.items():
        admitted, live = layout(arm, widths, stale, current)
        assert admitted.tolist() == [16, 1, 16, 5, 16, 5, 16, 5]
        if device:
            assert live.tolist() == [16, 0, 16, 2, 16, 1, 16, 4]
        else:
            assert np.array_equal(admitted, live)
        distribution(live)


def test_single_request_shortcut_stays_fixed():
    low = np.full((1, WIDTH), .1, dtype=np.float32)
    for arm, (_, device) in ARMS.items():
        a, v = layout(arm, np.array([5]), low, low)
        assert a[0] == 5
        assert v[0] == (0 if device else 5)


def test_independent_host_filter_changes_wide_copy_budget():
    widths = np.array([16])
    # The stale tail sits between the marginal cost and the C1 survival cutoff.
    stale = np.full((1, WIDTH), .99, dtype=np.float32)
    stale[0, 0] = .11
    current = np.full_like(stale, .99)
    for arm, (host, _) in ARMS.items():
        a, v = layout(arm, widths, stale, current)
        assert (a[0] == 0) == host
        assert np.array_equal(v, a)

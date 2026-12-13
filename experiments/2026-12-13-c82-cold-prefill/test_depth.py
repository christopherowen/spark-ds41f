"""An independent dependency check for grouped CED at the 1017 boundaries."""
import pytest


def valid_lengths(length, trim=0):
    """Propagate the number of provably exact rows after one local window."""
    result = []
    width = min(length, 2560)
    guaranteed = width
    for layer in range(20, 40):
        if layer in (24, 28, 32, 36):
            width = min(width, (40-layer)*128-trim)
            guaranteed = min(width, guaranteed)
        result.append(guaranteed)
        if guaranteed < length:
            guaranteed -= 127
    return result, guaranteed


@pytest.mark.parametrize("p", [513, 768, 1024, 1025, 1536, 1999, 2048, 2049,
                               2540, 2541, 2559, 2560, 2561, 4096, 31798, 1048576])
def test_cover(p):
    rows, final = valid_lengths(p)
    assert final >= 1
    assert min(rows) >= 128
    for i, count in enumerate(rows):
        assert count >= min(p, 1 + (20-i)*127)


def test_one_missing_row():
    rows, final = valid_lengths(31798, 4)
    assert final == 0
    assert rows[-1] == 127


def test_window_identity():
    # The longest affected layer-39 input starts 19*127 rows back.
    # A missing marker at the edge would affect the last output and live KV.
    for index in (24, 28, 32, 36):
        n = (40-index)*128
        earliest = 1 + (40-index)*127
        assert n >= earliest
        assert n-128 < earliest


@pytest.mark.parametrize("p", [513, 1024, 1535, 1536, 1999, 2047, 2048, 2559, 2560, 2561, 32768])
def test_last_window_ffn(p):
    # Reconstruct the causal support of the last window independently.
    needed = min(128, p)
    for layer in reversed(range(21, 40)):
        available = min(p, (40 - layer) * 128)
        assert needed <= available
        needed = min(p, needed + 127)
    assert needed <= min(p, 2560)

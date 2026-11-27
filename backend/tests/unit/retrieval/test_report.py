import pytest

from lex.retrieval.report import percentile


def test_percentiles_interpolate_between_ranks() -> None:
    values = [float(n) for n in range(1, 101)]

    assert percentile(values, 50) == pytest.approx(50.5)
    assert percentile(values, 95) == pytest.approx(95.05)
    assert percentile([3.0, 1.0], 50) == pytest.approx(2.0)
    assert percentile([7.0], 95) == 7.0

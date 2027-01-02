import numpy as np
import pandas as pd
import pytest

from pyextremes.extremes import get_extremes


def test_get_extremes():
    with pytest.raises(ValueError, match=r"invalid value.*method.*argument"):
        get_extremes(ts=pd.Series([1, 2, 3]), method="BAD METHOD", extremes_type="high")


@pytest.mark.parametrize("extremes_type", ["high", "low"])
@pytest.mark.parametrize(
    ("method", "kwargs"),
    [("POT", {"threshold": 0, "r": "24h"}), ("BM", {"block_size": "2D"})],
)
def test_duplicate_timestamps(method, kwargs, extremes_type):
    """
    Regression test for issue #105, where an extreme value at a repeated timestamp
    raised "setting an array element with a sequence".

    """
    sign = 1 if extremes_type == "high" else -1
    index = pd.to_datetime(["2021-01-01", "2021-01-02", "2021-01-02", "2021-01-04"])
    ts = pd.Series(sign * np.array([1.0, 2.0, 3.0, 5.0]), index=index)

    extremes = get_extremes(ts=ts, method=method, extremes_type=extremes_type, **kwargs)

    assert list(extremes.index) == [index[1], index[3]]
    assert list(extremes.values) == [3 * sign, 5 * sign]

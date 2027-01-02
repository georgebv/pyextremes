import numpy as np
import pandas as pd
import pytest

from pyextremes.extremes import get_extremes
from pyextremes.extremes.block_maxima import NoDataBlockWarning


def test_invalid_arguments(battery_wl):
    # Test wrong extremes_type value
    with pytest.raises(ValueError, match=r"invalid value.*extremes_type"):
        get_extremes(
            ts=battery_wl,
            method="BM",
            extremes_type="BAD EXTREMES_TYPE VALUE",
            block_size="365.2425D",
            errors="coerce",
        )

    # Test wrong block_size type
    with pytest.raises(TypeError, match=r"invalid type.*block_size"):
        get_extremes(
            ts=battery_wl,
            method="BM",
            extremes_type="high",
            block_size=1,
            errors="coerce",
        )

    # Test wrong errors value
    with pytest.raises(ValueError, match=r"invalid value.*errors.*argument"):
        get_extremes(
            ts=battery_wl,
            method="BM",
            extremes_type="high",
            block_size="365.2425D",
            errors="BAD ERRORS VALUE",
        )


@pytest.mark.parametrize("extremes_type", ["high", "low"])
def test_extreme_value_extraction(battery_wl, extremes_type):
    # Test errors=raise
    with pytest.raises(ValueError):
        get_extremes(
            ts=battery_wl,
            method="BM",
            extremes_type=extremes_type,
            block_size="365.2425D",
            errors="raise",
        )

    # Test errors=ignore
    with pytest.warns(NoDataBlockWarning, match=r"blocks contained no data"):
        extremes_ignored = get_extremes(
            ts=battery_wl,
            method="BM",
            extremes_type=extremes_type,
            block_size="365.2425D",
            errors="ignore",
        )
        assert len(extremes_ignored) == 96

    # Test errors=coerce
    with pytest.warns(NoDataBlockWarning, match=r"blocks contained no data"):
        extremes_coerced = get_extremes(
            ts=battery_wl,
            method="BM",
            extremes_type=extremes_type,
            block_size="365.2425D",
            errors="coerce",
        )
        assert len(extremes_coerced) == 100

    if extremes_type == "high":
        assert np.isclose(extremes_ignored.max(), extremes_coerced.max())
    else:
        assert np.isclose(extremes_ignored.min(), extremes_coerced.min())
    assert np.isclose(extremes_ignored.mean(), extremes_coerced.mean())


@pytest.mark.parametrize("extremes_type", ["high", "low"])
def test_min_last_block(battery_wl, extremes_type):
    with pytest.warns(NoDataBlockWarning, match=r"blocks contained no data"):
        extremes_full = get_extremes(
            ts=battery_wl,
            method="BM",
            extremes_type=extremes_type,
            block_size="365.2425D",
            errors="coerce",
            min_last_block=None,
        )
    with pytest.warns(NoDataBlockWarning, match=r"blocks contained no data"):
        extremes_trimmed = get_extremes(
            ts=battery_wl,
            method="BM",
            extremes_type=extremes_type,
            block_size="365.2425D",
            errors="coerce",
            min_last_block=0.9,
        )
    assert len(extremes_full) - len(extremes_trimmed) == 1
    assert np.allclose(
        extremes_full.values[:-1], extremes_trimmed.values, atol=0.01, rtol=0
    )


@pytest.mark.parametrize("extremes_type", ["high", "low"])
def test_all_nan_block(extremes_type):
    sign = 1 if extremes_type == "high" else -1
    kwargs = {
        "ts": sign
        * pd.Series(
            [1, 2, np.nan, np.nan, 3, 5],
            index=pd.date_range("2021-01-01", periods=6),
        ),
        "method": "BM",
        "extremes_type": extremes_type,
        "block_size": "2D",
    }

    # Test errors=raise
    with pytest.raises(ValueError, match=r"no data in block"):
        get_extremes(errors="raise", **kwargs)
    with pytest.raises(ValueError, match=r"0 observations, min_block_count=2"):
        get_extremes(errors="raise", min_block_count=2, **kwargs)

    # Test errors=ignore
    with pytest.warns(NoDataBlockWarning, match=r"1 blocks contained no data"):
        extremes = get_extremes(errors="ignore", **kwargs)
    assert list(extremes.index) == list(pd.to_datetime(["2021-01-02", "2021-01-06"]))
    assert list(extremes) == [2 * sign, 5 * sign]

    # Test errors=coerce
    with pytest.warns(NoDataBlockWarning, match=r"1 blocks contained no data"):
        extremes = get_extremes(errors="coerce", **kwargs)
    assert list(extremes.index) == list(
        pd.to_datetime(["2021-01-02", "2021-01-04", "2021-01-06"])
    )
    assert list(extremes) == [2 * sign, 3.5 * sign, 5 * sign]

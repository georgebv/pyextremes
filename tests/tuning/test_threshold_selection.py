import numpy as np
import pandas as pd
import pytest

from pyextremes.tuning.threshold_selection import _calculate_modified_parameters


@pytest.mark.parametrize("alpha", [None, 0.95])
def test_parameter_stability_low_mirrors_high(alpha):
    ts = pd.Series(
        np.random.default_rng(0).standard_t(5, size=5000),
        index=pd.date_range("2000", periods=5000, freq="D"),
    )
    high = _calculate_modified_parameters((ts, "high", 2.0, "24h", alpha, 20, 1))
    low = _calculate_modified_parameters((-ts, "low", -2.0, "24h", alpha, 20, 1))

    assert low.pop("threshold") == -high.pop("threshold")
    assert low == pytest.approx(high)
    if alpha is not None:
        assert low["shape_ci_lower"] < low["shape"] < low["shape_ci_upper"]
        assert low["scale_ci_lower"] < low["scale"] < low["scale_ci_upper"]

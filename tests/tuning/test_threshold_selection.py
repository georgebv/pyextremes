import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pyextremes.tuning.threshold_selection import (
    _calculate_modified_parameters,
    plot_threshold_stability,
)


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


@pytest.mark.parametrize("extremes_type", ["high", "low"])
@pytest.mark.parametrize("alpha", [None, 0.95])
def test_threshold_without_exceedances_is_left_out(extremes_type, alpha):
    sign = 1 if extremes_type == "high" else -1
    ts = sign * pd.Series(
        np.random.default_rng(0).standard_t(5, size=1000),
        index=pd.date_range("2000", periods=1000, freq="D"),
    )
    thresholds = [sign * 2.0, sign * (abs(ts).max() + 1)]
    axes = plot_threshold_stability(
        ts,
        return_period=10,
        thresholds=thresholds,
        extremes_type=extremes_type,
        alpha=alpha,
        n_samples=10,
    )

    # Shape, scale, and return values have confidence bounds; AIC scores do not
    n_bounds = 0 if alpha is None else 2
    for ax, n_lines in zip(axes, [1 + n_bounds, 1 + n_bounds, 2 * (1 + n_bounds), 2]):
        assert len(ax.lines) == n_lines
        for line in ax.lines:
            values = dict(zip(line.get_xdata(), line.get_ydata()))
            assert np.isfinite(values[thresholds[0]])
            assert np.isnan(values[thresholds[1]])
    plt.close("all")

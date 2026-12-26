"""Descriptive statistics of the data."""

import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.data_overview import next_day_correlations


def test_correlations_look_at_the_following_day():
    values = np.random.default_rng(0).lognormal(size=200)
    data = pd.DataFrame({"volatility": values, "vix": np.append(values[1:], 1.0), "total_return": -np.log(values)})
    correlations = next_day_correlations(data)
    assert correlations["log_vix"] == pytest.approx(1)
    assert abs(correlations["log_volatility"]) < 0.2
    assert correlations["total_return"] == pytest.approx(-correlations["log_volatility"])

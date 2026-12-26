"""Separation between the days to learn from and the days to be judged on."""

import numpy as np
import pandas as pd
import pytest

from volatility_forecasting import config
from volatility_forecasting.data import before_test
from volatility_forecasting.folds import make_fold

DAYS = pd.bdate_range("2014-01-01", "2016-12-31", name="date")
START, END = "2016-01-01", "2016-06-30"


@pytest.fixture
def assets():
    generator = np.random.default_rng(0)
    tables = {ticker: pd.DataFrame({"total_return": generator.normal(0, 0.01, len(DAYS)),
                                    "volatility": generator.lognormal(-2, 0.5, len(DAYS)),
                                    "vix": generator.lognormal(-1.6, 0.3, len(DAYS))}, index=DAYS)
              for ticker in (config.MARKET, "XLB", "XLC")}
    tables["XLC"].loc[:"2015-06-30", ["total_return", "volatility"]] = np.nan
    return tables


def test_learning_ends_before_the_period_begins(assets):
    fold = make_fold(assets, START, END)
    following = pd.Series(DAYS, index=DAYS).shift(-1)
    assert following[fold.pool.inputs.index].max() < pd.Timestamp(START)
    assert following[fold.validation.inputs.index].min() >= pd.Timestamp(START)
    assert following[fold.validation.inputs.index].max() <= pd.Timestamp(END)


def test_what_is_learned_does_not_depend_on_the_period_to_forecast(assets):
    altered = {ticker: pd.concat([data.loc[data.index < START], 3 * data.loc[data.index >= START]])
               for ticker, data in assets.items()}
    before, after = make_fold(assets, START, END), make_fold(altered, START, END)
    pd.testing.assert_frame_equal(before.pool.inputs, after.pool.inputs)
    pd.testing.assert_series_equal(before.pool.target, after.pool.target)
    assert (before.mean, before.scale) == (after.mean, after.scale)


def test_sector_with_a_short_history_is_left_out(assets):
    fold = make_fold(assets, START, END)
    assert len(fold.pool.target) == 2 * len(fold.market.target)


def test_units_of_the_market_are_undone(assets):
    fold = make_fold(assets, START, END)
    first_day = DAYS[DAYS >= START][0]
    expected = np.log(assets[config.MARKET].loc[first_day, "volatility"])
    assert fold.logarithm(fold.validation.target).iloc[0] == pytest.approx(expected)


def test_no_day_of_the_test_period_is_used_for_the_choices():
    days = pd.bdate_range("2021-12-01", "2022-02-01")
    assert before_test({"SPY": pd.DataFrame(index=days)})["SPY"].index[-1] < pd.Timestamp(config.TEST[0])

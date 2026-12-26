"""Variables against values computed by hand, and absence of information from the future."""

import numpy as np
import pandas as pd
import pytest

from volatility_forecasting import config
from volatility_forecasting.features import all_inputs, averages, calendar, daily_series, lags, make_sample

DAYS = pd.bdate_range("2015-01-01", periods=250, name="date")
CUTOFF = 180


@pytest.fixture
def data():
    generator = np.random.default_rng(0)
    return pd.DataFrame({"total_return": generator.normal(0, 0.01, len(DAYS)),
                         "volatility": generator.lognormal(-2, 0.5, len(DAYS)),
                         "vix": generator.lognormal(-1.6, 0.3, len(DAYS))}, index=DAYS)


def test_lags_count_back_from_the_day_of_the_forecast(data):
    row = lags(daily_series(data)).iloc[40]
    assert row["volatility_0"] == pytest.approx(np.log(data["volatility"].iloc[40]))
    assert row["vix_21"] == pytest.approx(np.log(data["vix"].iloc[19]))
    assert row["return_3"] == pytest.approx(data["total_return"].iloc[37])
    assert row["fall_3"] == pytest.approx(min(data["total_return"].iloc[37], 0))


def test_averages_end_on_the_day_of_the_forecast(data):
    row = averages(daily_series(data)).iloc[200]
    logs = np.log(data[["volatility", "vix"]])
    assert row["volatility_mean_5"] == pytest.approx(logs["volatility"].iloc[196:201].mean())
    assert row["vix_mean_66"] == pytest.approx(logs["vix"].iloc[135:201].mean())
    assert row["return_sum_22"] == pytest.approx(data["total_return"].iloc[179:201].sum())


def test_calendar_describes_the_following_trading_day():
    days = pd.DatetimeIndex(["2019-11-27", "2019-11-29", "2019-12-02", "2019-12-23", "2019-12-24", "2019-12-26",
                             "2020-01-17", "2020-01-21"])
    table = calendar(days)
    assert table.index[table["early_close"] == 1].tolist() == [days[0], days[3]]
    assert table.index[table["monday"] == 1].tolist() == [days[1], days[2]]
    assert table.index[table["end_of_year"] == 1].tolist() == [days[4]]
    assert table.loc["2020-01-17", ["tuesday", "after_long_break"]].tolist() == [1, 1]
    assert table.iloc[-1].isna().all()


def test_target_is_the_following_day_and_decides_the_period(data):
    series = daily_series(data)
    sample = make_sample(lags(series), series, DAYS[30], DAYS[45])
    assert (sample.inputs.index[0], sample.inputs.index[-1]) == (DAYS[29], DAYS[44])
    assert sample.target.iloc[0] == pytest.approx(np.log(data["volatility"].iloc[30]))


def test_inputs_do_not_change_when_later_data_change(data):
    altered = data.copy()
    altered.iloc[CUTOFF + 1:] *= 3
    before, after = (all_inputs(daily_series(table)).iloc[:CUTOFF + 1] for table in (data, altered))
    pd.testing.assert_frame_equal(before, after)


def test_days_without_a_full_history_or_a_target_are_left_out(data):
    data.iloc[200, data.columns.get_loc("volatility")] = np.nan
    series = daily_series(data)
    sample = make_sample(all_inputs(series), series, DAYS[0], DAYS[-1])
    assert sample.inputs.index[0] == DAYS[max(config.VOLATILITY_AVERAGES) - 1]
    assert sample.inputs.index[-1] == DAYS[198]

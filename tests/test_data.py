"""Construction of the daily data, measure of volatility and integrity of the stored snapshot."""

import numpy as np
import pandas as pd
import pytest

from volatility_forecasting import config
from volatility_forecasting.data import (build_market, build_sectors, daily_volatility, load_snapshot, load_table,
                                         snapshot_dir, validate)

RANGES = list(config.RANGE_TICKERS.values())
NEEDS_DATA = pytest.mark.skipif(not snapshot_dir().exists(), reason="the data have not been downloaded")


@pytest.fixture
def prices():
    days = pd.bdate_range("2000-05-01", "2000-08-10")
    close = pd.Series(np.linspace(100, 120, len(days)), index=days)
    fields = {"High": close * 1.01, "Low": close * 0.99, "Adj Close": close}
    return pd.concat({(field, ticker): values for field, values in fields.items() for ticker in config.RANGE_TICKERS},
                     axis=1)


def test_market_covers_complete_months_of_the_sample(prices):
    market = build_market(prices)
    assert market.index[0] == pd.Timestamp(config.FIRST_DAY)
    assert market.index[-1] == pd.Timestamp("2000-07-31")


def test_returns_and_ranges(prices):
    market = build_market(prices)
    close = prices["Adj Close"][config.MARKET]
    assert market["total_return"].iloc[0] == pytest.approx(np.log(close["2000-06-01"] / close["2000-05-31"]))
    assert market[RANGES].to_numpy() == pytest.approx(np.log(1.01 / 0.99))


def test_missing_price_is_rejected(prices):
    prices.loc["2000-06-14", ("High", "IVV")] = np.nan
    with pytest.raises(ValueError, match="range_ivv"):
        build_market(prices)


def test_sector_is_missing_before_it_exists_and_on_days_without_trades(prices):
    sectors = pd.concat({(field, ticker): prices[field]["SPY"] for field in ("High", "Low", "Adj Close")
                         for ticker in config.SECTORS}, axis=1)
    sectors.loc[:"2000-06-20", (slice(None), "XLC")] = np.nan
    sectors.loc["2000-07-05", ("Low", "XLRE")] = sectors.loc["2000-07-05", ("High", "XLRE")]
    table = build_sectors(sectors)
    assert table["range_XLC"].first_valid_index() == pd.Timestamp("2000-06-21")
    assert table.index[table["range_XLRE"].isna()].tolist() == [pd.Timestamp("2000-07-05")]


def test_volatility_ignores_one_wrong_range():
    ranges = pd.DataFrame([[0.01, 0.01, 0.01], [0.01, 0.30, 0.01]], columns=RANGES)
    expected = 0.01 / np.sqrt(4 * np.log(2)) * np.sqrt(252)
    assert daily_volatility(ranges).to_numpy() == pytest.approx(expected)


def test_volatility_recovers_that_of_a_simulated_market():
    steps, days, yearly = 2000, 1500, 0.20
    moves = np.random.default_rng(0).normal(0, yearly / np.sqrt(252 * steps), (days, steps))
    path = np.hstack([np.zeros((days, 1)), moves.cumsum(axis=1)])
    ranges = pd.DataFrame({column: np.ptp(path, axis=1) for column in RANGES})
    assert np.sqrt((daily_volatility(ranges) ** 2).mean()) == pytest.approx(yearly, rel=0.05)


def test_periods_follow_each_other_without_gaps():
    limits = [pd.Timestamp(day) for period in config.PERIODS.values() for day in period]
    assert limits == sorted(limits)
    assert all(start - end == pd.Timedelta(days=1) for end, start in zip(limits[1::2], limits[2::2]))


@NEEDS_DATA
def test_stored_market_data_are_complete():
    market = load_table("market")
    validate(market)
    assert list(market.columns) == ["total_return", *RANGES]
    assert market.index[-1] <= pd.Timestamp(config.TEST[1])


@NEEDS_DATA
def test_loaded_data_are_complete():
    assets = load_snapshot()
    market = assets[config.MARKET]
    assert list(assets) == [config.MARKET, *config.SECTORS]
    assert market.notna().all().all()
    assert (market[["volatility", "vix"]] > 0).all().all()
    assert all(data.index.equals(market.index) for data in assets.values())

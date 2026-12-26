"""Download prices and the VIX, and store and load the dated snapshot.

The daily data of an asset are a table with one row per trading day and what is known after its close: total_return,
volatility and vix, in decimals. The assets are a dictionary of these tables, the market first and then the sectors.
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from volatility_forecasting import config


def download_prices(end: str) -> pd.DataFrame:
    """Daily high, low and adjusted close of every ticker, from the month before the sample to the day before `end`."""
    start = pd.Timestamp(config.FIRST_DAY) - pd.DateOffset(months=1)
    return yf.download([*config.RANGE_TICKERS, *config.SECTORS], start=start, end=end, auto_adjust=False, progress=False)


def download_vix() -> pd.Series:
    """Closing value of the VIX, in percent per year, from the file published by Cboe."""
    response = requests.get(config.VIX_URL, timeout=config.HTTP_TIMEOUT_SECONDS)
    response.raise_for_status()
    table = pd.read_csv(io.StringIO(response.text))
    return pd.Series(table["CLOSE"].to_numpy(), index=pd.to_datetime(table["DATE"], format="%m/%d/%Y"),
                     name="vix").rename_axis("date")


def build_market(prices: pd.DataFrame) -> pd.DataFrame:
    """Return of the market and the three high-low ranges, day by day, up to the last complete month.

    total_return: log return from close to close, dividends included
    range_*:      logarithm of the highest price of the day over the lowest
    """
    market = pd.DataFrame({"total_return": np.log(prices["Adj Close"][config.MARKET]).diff()})
    for ticker, column in config.RANGE_TICKERS.items():
        market[column] = np.log(prices["High"][ticker] / prices["Low"][ticker])
    market = complete_months(market)
    validate(market)
    return market


def build_sectors(prices: pd.DataFrame) -> pd.DataFrame:
    """Return and range of every sector ETF, one column each, missing before the ETF exists.

    A day without any difference between high and low is a day without trades, and is left missing.
    """
    columns = {}
    for ticker in config.SECTORS:
        high_low = np.log(prices["High"][ticker] / prices["Low"][ticker])
        columns[f"return_{ticker}"] = np.log(prices["Adj Close"][ticker]).diff()
        columns[f"range_{ticker}"] = high_low.where(high_low > 0)
    return complete_months(pd.DataFrame(columns))


def complete_months(table: pd.DataFrame) -> pd.DataFrame:
    last = table.index[-1].to_period("M") - 1
    return table.loc[config.FIRST_DAY:last.end_time].rename_axis("date")


def validate(market: pd.DataFrame) -> None:
    """Raise if a value is missing, if a range is not positive or if the days are not in order."""
    if market.isna().any().any():
        raise ValueError(f"Missing values in {list(market.columns[market.isna().any()])}.")
    if (market[list(config.RANGE_TICKERS.values())] <= 0).any().any():
        raise ValueError("A day has a high that does not exceed the low.")
    if not (market.index.is_monotonic_increasing and market.index.is_unique):
        raise ValueError("The days are repeated or out of order.")


def daily_volatility(ranges: pd.DataFrame) -> pd.Series:
    """Volatility of each day per year, in decimals, from the high-low range as in Parkinson (1980).

    The median of the three ranges ignores a wrong high or low as long as the other two series are right.
    """
    return parkinson(ranges.median(axis=1)).rename("volatility")


def parkinson(high_low: pd.Series) -> pd.Series:
    """Volatility per year implied by the logarithm of the high over the low."""
    return high_low / np.sqrt(4 * np.log(2)) * np.sqrt(config.TRADING_DAYS_PER_YEAR)


def measurement_noise(days: int, steps: int, seed: int) -> float:
    """Standard deviation of the logarithm of the measured volatility when the true one never changes.

    It is the error that would remain after a perfect forecast; the prices follow a simulated random walk.
    """
    generator = np.random.default_rng(seed)
    ranges = [np.ptp(np.append(0, generator.standard_normal(steps).cumsum())) for _ in range(days)]
    return float(np.log(ranges).std())


def snapshot_dir() -> Path:
    return config.DATA_DIR / f"snapshot_{config.SNAPSHOT_DATE}"


def save_table(table: pd.DataFrame, name: str, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    table.to_csv(directory / f"{name}.csv", float_format="%.8f", lineterminator="\n")


def save_vix(vix: pd.Series, directory: Path) -> None:
    vix.to_csv(directory / "vix.csv", float_format="%.2f", lineterminator="\n")


def load_table(name: str, directory: Path | None = None) -> pd.DataFrame:
    return pd.read_csv((directory or snapshot_dir()) / f"{name}.csv", index_col="date", parse_dates=True)


def load_snapshot(directory: Path | None = None) -> dict[str, pd.DataFrame]:
    """The daily data of the market and of the sectors."""
    directory = directory or snapshot_dir()
    if not directory.exists():
        raise FileNotFoundError("The data are not distributed with the repository: run python scripts/download_data.py")
    market, sectors = load_table("market", directory), load_table("sectors", directory)
    vix = load_table("vix", directory)["vix"].reindex(market.index) / 100
    if vix.isna().any():
        raise ValueError(f"The VIX is missing on {vix.isna().sum()} days of the sample.")
    volatility = daily_volatility(market[list(config.RANGE_TICKERS.values())])
    assets = {config.MARKET: pd.concat([market["total_return"], volatility, vix], axis=1)}
    for ticker in config.SECTORS:
        assets[ticker] = pd.DataFrame({"total_return": sectors[f"return_{ticker}"],
                                       "volatility": parkinson(sectors[f"range_{ticker}"]), "vix": vix})
    return assets


def period(data: pd.DataFrame, name: str) -> pd.DataFrame:
    """The days of one of the periods in config.PERIODS."""
    return data.loc[slice(*config.PERIODS[name])]


def before_test(assets: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The days before the test period: every choice is made on these alone."""
    return {ticker: data.loc[data.index < config.TEST[0]] for ticker, data in assets.items()}

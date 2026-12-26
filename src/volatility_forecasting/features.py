"""Variables of the models. Row t holds only what is known after the close of day t; the target is day t+1."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from volatility_forecasting import config

SERIES = ("volatility", "vix", "return", "fall")
LAGS = [f"{name}_{lag}" for name in SERIES for lag in range(config.LAGS)]
VOLATILITY_LAGS = LAGS[:config.LAGS]
HAR = ["volatility_0", "volatility_mean_5", "volatility_mean_22"]  # last day, week and month, as in Corsi (2009)


@dataclass(frozen=True)
class Sample:
    """Inputs and target of the same days; both are indexed by the day in which the forecast is made.

    inputs: days x variables
    target: logarithm of the volatility of the following trading day
    """
    inputs: pd.DataFrame
    target: pd.Series

    def only(self, variables: list[str]) -> "Sample":
        return Sample(self.inputs[variables], self.target)


def daily_series(data: pd.DataFrame) -> pd.DataFrame:
    """The four series of every day: logarithms of volatility and VIX, return, and return when negative."""
    return pd.DataFrame({"volatility": np.log(data["volatility"]), "vix": np.log(data["vix"]),
                         "return": data["total_return"], "fall": data["total_return"].clip(upper=0)})


def lags(series: pd.DataFrame) -> pd.DataFrame:
    """The last config.LAGS values of each series; the number in the name counts the days back from day t."""
    return pd.concat({f"{name}_{lag}": series[name].shift(lag) for name in SERIES for lag in range(config.LAGS)},
                     axis=1)


def averages(series: pd.DataFrame) -> pd.DataFrame:
    """Volatility and VIX over longer periods, and the return of the last week and month."""
    volatility = {f"volatility_mean_{days}": series["volatility"].rolling(days).mean()
                  for days in config.VOLATILITY_AVERAGES}
    vix = {f"vix_mean_{days}": series["vix"].rolling(days).mean() for days in config.VIX_AVERAGES}
    returns = {f"return_sum_{days}": series["return"].rolling(days).sum() for days in config.RETURN_SUMS}
    return pd.DataFrame(volatility | vix | returns)


def calendar(days: pd.DatetimeIndex) -> pd.DataFrame:
    """What the calendar says about the trading day after each day, which is known in advance; Friday has no column."""
    following = pd.Series(days, index=days).shift(-1)
    month, day, weekday = following.dt.month, following.dt.day, following.dt.day_of_week
    table = pd.DataFrame({name: weekday == number for number, name in
                          enumerate(("monday", "tuesday", "wednesday", "thursday"))})
    table["after_long_break"] = (following - pd.Series(days, index=days)).dt.days > 3
    table["early_close"] = (((month == 11) & (weekday == 4) & day.between(23, 29))  # the day after Thanksgiving
                            | ((month == 12) & (day == 24)) | ((month == 7) & (day == 3)))
    table["end_of_year"] = (month == 12) & (day >= 26)
    return table.astype(float).where(following.notna())


def all_inputs(series: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([lags(series), averages(series), calendar(series.index)], axis=1)


def make_sample(inputs: pd.DataFrame, series: pd.DataFrame, start: str, end: str) -> Sample:
    """Days with complete inputs whose following trading day, the one to predict, is between start and end."""
    target = series["volatility"].shift(-1).rename("target")
    target_day = pd.Series(series.index, index=series.index).shift(-1)
    chosen = target_day.between(start, end) & inputs.notna().all(axis=1) & target.notna()
    return Sample(inputs[chosen], target[chosen])

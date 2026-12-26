"""Division of the days: for every validation period, the days before it to learn from and its own days to be judged on."""

from dataclasses import dataclass

import pandas as pd

from volatility_forecasting import config
from volatility_forecasting.features import Sample, all_inputs, daily_series, make_sample


@dataclass(frozen=True)
class Fold:
    """Samples of one period to forecast. Every asset is expressed in its own units, so that they can be pooled.

    market:     days of the market before the period
    pool:       the same days for the market and for the sectors, one below the other
    validation: days of the market in the period
    mean, scale: average and standard deviation of the logarithm of the market's volatility before the period
    """
    market: Sample
    pool: Sample
    validation: Sample
    mean: float
    scale: float

    def logarithm(self, values: pd.Series) -> pd.Series:
        """From the units of the market back to the logarithm of its volatility."""
        return self.mean + self.scale * values


def in_own_units(series: pd.DataFrame, end: pd.Timestamp) -> tuple[pd.DataFrame, float, float]:
    """Volatility and returns relative to the usual ones of the asset, measured up to `end`; the VIX is common to all."""
    past = series.loc[:end]
    mean, scale = past["volatility"].mean(), past["volatility"].std()
    returns = series[["return", "fall"]] / past["return"].std()
    return returns.assign(volatility=(series["volatility"] - mean) / scale, vix=series["vix"]), mean, scale


def make_fold(assets: dict[str, pd.DataFrame], start: str, end: str) -> Fold:
    """Everything before `start` is for learning; a sector with too short a history is left out."""
    last = pd.Timestamp(start) - pd.Timedelta(days=1)
    learning, validation, units = [], None, None
    for ticker, data in assets.items():
        series, mean, scale = in_own_units(daily_series(data), last)
        inputs = all_inputs(series)
        sample = make_sample(inputs, series, config.FIRST_DAY, last)
        if ticker == config.MARKET:
            validation, units = make_sample(inputs, series, start, end), (mean, scale)
        if len(sample.target) >= config.MINIMUM_ASSET_DAYS:
            learning.append(sample)
    pool = Sample(pd.concat([sample.inputs for sample in learning]), pd.concat([sample.target for sample in learning]))
    return Fold(learning[0], pool, validation, *units)


def validation_folds(assets: dict[str, pd.DataFrame]) -> dict[str, Fold]:
    return {name: make_fold(assets, *period) for name, period in config.VALIDATION.items()}

"""Accuracy of the forecasts. Forecasts and targets are logarithms of volatility."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from volatility_forecasting.folds import Fold


def rmse(target: pd.Series, forecast: pd.Series) -> float:
    return float(np.sqrt(((target - forecast) ** 2).mean()))


def accuracy(target: pd.Series, forecast: pd.Series, training_mean: float) -> dict[str, float]:
    """rmse: root mean squared error of the logarithm, the quantity minimized by the models
    mae_points: mean absolute error of volatility, per year in decimals
    r_squared: share of the squared error of a constant forecast, the training mean, that the model removes"""
    return {
        "rmse": rmse(target, forecast),
        "mae_points": (np.exp(target) - np.exp(forecast)).abs().mean(),
        "r_squared": 1 - ((target - forecast) ** 2).sum() / ((target - training_mean) ** 2).sum(),
    }


def diebold_mariano(target: pd.Series, forecast: pd.Series, benchmark: pd.Series) -> dict[str, float]:
    """Test of equal accuracy of Diebold and Mariano (1995) on the squared errors, day by day.

    The standard error of the average difference allows for correlation between neighboring days (Newey and West, 1987).
    A negative statistic means that the forecast is more accurate than the benchmark.
    """
    difference = ((target - forecast) ** 2 - (target - benchmark) ** 2).to_numpy()
    days, centered = len(difference), difference - difference.mean()
    lags = int(4 * (days / 100) ** (2 / 9))
    variance = centered @ centered / days
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (centered[lag:] @ centered[:-lag]) / days
    statistic = difference.mean() / np.sqrt(variance / days)
    return {"difference": difference.mean(), "statistic": statistic, "p_value": 2 * norm.sf(abs(statistic))}


def validation_accuracy(folds: dict[str, Fold], forecasts: dict[str, pd.Series]) -> dict[str, float]:
    """The accuracy averaged over the validation periods, then the RMSE of each; forecasts in the units of the folds."""
    periods = {name: accuracy(fold.logarithm(fold.validation.target), fold.logarithm(forecasts[name]),
                              fold.logarithm(fold.market.target).mean()) for name, fold in folds.items()}
    return pd.DataFrame(periods).mean(axis=1).to_dict() | {name: values["rmse"] for name, values in periods.items()}

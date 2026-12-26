"""The test period: every model learns once from all the days before it, with the choices made on the validation periods."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from volatility_forecasting import config
from volatility_forecasting.boosting import fit_trees
from volatility_forecasting.evaluation import accuracy, diebold_mariano
from volatility_forecasting.features import HAR
from volatility_forecasting.folds import Fold, make_fold
from volatility_forecasting.linear import ESTIMATORS, fit, predict
from volatility_forecasting.linear_overview import on_forecast_day
from volatility_forecasting.neural import Settings, train_all
from volatility_forecasting.nonlinear_overview import chosen_settings, lasso_penalty, lowest_error
from volatility_forecasting.plotting import ACCENT, LINE, SECONDARY, error_gains, forecast_history, save_figure
from volatility_forecasting.recurrent_overview import recurrent_settings
from volatility_forecasting.tables import as_text, read_table, save_csv, save_latex

LABELS = {"today": "Same as today", "har": "HAR", "lasso": "Lasso", "boosting": "Boosted trees",
          "network": "Average of ten networks", "lstm": "Average of ten LSTMs"}
BENCHMARKS = ("har", "lasso")


def average_of_networks(fold: Fold, settings: list[Settings]) -> list[pd.Series]:
    """For each settings, the average forecast of the networks trained with every seed on the pool."""
    trained = iter(train_all({"pool": (fold.pool, {})}, [("pool", choice, seed) for choice in settings
                                                          for seed in config.SEEDS]))
    return [sum(next(trained).predict(fold.validation.inputs) for _ in config.SEEDS) / len(config.SEEDS)
            for _ in settings]


def forecast(fold: Fold) -> pd.DataFrame:
    """The logarithm of volatility and its forecasts, one column per model, on the days in which they are made."""
    inputs = fold.validation.inputs
    trees = read_table("boosting_grid").query("source == 'pool'").set_index("leaves")
    leaves = trees["validation_rmse"].idxmin()
    boosted = fit_trees(fold.pool, leaves, trees.loc[leaves, "trees"])
    network, lstm = average_of_networks(fold, [chosen_settings(),
                                               recurrent_settings(lowest_error(read_table("recurrent_grid")))])
    return fold.logarithm(pd.DataFrame({
        "target": fold.validation.target,
        "today": inputs["volatility_0"],
        "har": predict(fit(fold.market.only(HAR), LinearRegression()), inputs[HAR]),
        "lasso": predict(fit(fold.pool, ESTIMATORS["lasso"](lasso_penalty("pool"))), inputs),
        "boosting": boosted.predict(inputs),
        "network": network,
        "lstm": lstm,
    }))


def compare(forecasts: pd.DataFrame, training_mean: float) -> pd.DataFrame:
    """Accuracy of every model and its tests of equal accuracy against the benchmarks."""
    target, rows = forecasts["target"], {}
    for model in LABELS:
        rows[model] = accuracy(target, forecasts[model], training_mean)
        for benchmark in BENCHMARKS:
            if model != benchmark:
                test = diebold_mariano(target, forecasts[model], forecasts[benchmark])
                rows[model] |= {f"{name}_{benchmark}": test[name] for name in ("statistic", "p_value")}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")


def errors_by_year(forecasts: pd.DataFrame) -> pd.DataFrame:
    """RMSE of every model in each year of the forecast days."""
    squared = forecasts[list(LABELS)].sub(forecasts["target"], axis=0) ** 2
    return np.sqrt(squared.groupby(squared.index.year).mean()).rename_axis("year")


def display_comparison(table: pd.DataFrame) -> pd.DataFrame:
    columns = {"rmse": ("Error", ".4f"), "r_squared": ("$R^2$", ".3f"), "mae_points": ("Miss", ".1%"),
               "statistic_har": ("DM, HAR", ".1f"), "p_value_har": ("$p$", ".3f"),
               "statistic_lasso": ("DM, lasso", ".1f"), "p_value_lasso": ("$p$ ", ".3f")}
    shown = {heading: table[column].map(lambda value, style=style: as_text(value, style))
             for column, (heading, style) in columns.items()}
    return pd.DataFrame(shown).rename(index=LABELS).rename_axis(None)


def display_years(table: pd.DataFrame) -> pd.DataFrame:
    return table.T.map("{:.3f}".format).rename(index=LABELS, columns=str).rename_axis(None)


def main(assets: dict[str, pd.DataFrame]) -> None:
    fold = make_fold(assets, *config.TEST)
    forecasts = forecast(fold)
    table = compare(forecasts, fold.logarithm(fold.market.target).mean())
    save_csv(table, "test_accuracy", decimals=8)
    save_latex(display_comparison(table), "test_accuracy")

    forecasts = forecasts.set_axis(on_forecast_day(forecasts["target"], assets[config.MARKET].index).index)
    save_csv(np.exp(forecasts).rename_axis("date"), "test_forecasts")
    years = errors_by_year(forecasts)
    save_csv(years, "test_years")
    save_latex(display_years(years), "test_years")

    gains = {LABELS[model]: ((forecasts["har"] - forecasts["target"]) ** 2
                             - (forecasts[model] - forecasts["target"]) ** 2).cumsum()
             for model in ("lasso", "boosting", "network", "lstm")}
    save_figure(error_gains(pd.DataFrame(gains)), "test_gains")
    shown = np.exp(forecasts.loc[slice(*config.TEST_FIGURE)])
    save_figure(forecast_history(shown["target"], {"HAR": (ACCENT, shown["har"]), "Lasso": (LINE, shown["lasso"]),
                                                   "Average of ten networks": (SECONDARY, shown["network"])},
                                 "The spring of 2025, forecast one day ahead (log scale)"), "test_forecasts")

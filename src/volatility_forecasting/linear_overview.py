"""Linear models on the validation periods: accuracy, effect of the penalty, selected variables and an example."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from volatility_forecasting import config
from volatility_forecasting.data import before_test
from volatility_forecasting.evaluation import validation_accuracy
from volatility_forecasting.features import (HAR, LAGS, VOLATILITY_LAGS, Sample, all_inputs, daily_series,
                                             make_sample)
from volatility_forecasting.folds import Fold, validation_folds
from volatility_forecasting.linear import (ESTIMATORS, average_errors, coefficients, fit, penalty_path, predict,
                                           sample_error, selection_frequency, training_size_errors, unit_coefficients)
from volatility_forecasting.plotting import (ACCENT, LINE, forecast_history, lasso_selection, penalty_paths,
                                             save_figure, training_size)
from volatility_forecasting.tables import as_text, save_csv, save_latex

LABELS = {"today": "Same as today", "har": "HAR", "volatility_lags": "Least squares, 22 volatilities",
          "har_extended": "HAR with VIX and fall", "lags": "Least squares, 22 days of each series",
          "ols": "Least squares, all the variables", "ridge": "Ridge", "lasso": "Lasso",
          "lasso_pool": "Lasso, learning from the sectors too"}
Forecasts = dict[str, dict[str, pd.Series]]  # model, then validation period


def compare(folds: dict[str, Fold], penalties: dict[str, float]) -> tuple[pd.DataFrame, Forecasts]:
    """Accuracy of every model, averaged over the validation periods, and its forecasts."""
    everything = list(folds["2018-2021"].market.inputs.columns)
    models = {
        "har": ("market", HAR, LinearRegression()),
        "volatility_lags": ("market", VOLATILITY_LAGS, LinearRegression()),
        "har_extended": ("market", [*HAR, "vix_0", "fall_0"], LinearRegression()),
        "lags": ("market", LAGS, LinearRegression()),
        "ols": ("market", everything, LinearRegression()),
        "ridge": ("market", everything, ESTIMATORS["ridge"](penalties["ridge"])),
        "lasso": ("market", everything, ESTIMATORS["lasso"](penalties["lasso"])),
        "lasso_pool": ("pool", everything, ESTIMATORS["lasso"](penalties["lasso_pool"])),
    }
    forecasts = {"today": {name: fold.validation.inputs["volatility_0"] for name, fold in folds.items()}}
    rows = {"today": {"variables": 0} | validation_accuracy(folds, forecasts["today"])}
    for label, (source, variables, estimator) in models.items():
        forecasts[label], errors, used = {}, [], []
        for name, fold in folds.items():
            model = fit(getattr(fold, source).only(variables), estimator)
            forecasts[label][name] = predict(model, fold.validation.inputs[variables])
            errors.append(fold.scale * sample_error(model, fold.market.only(variables)))
            used.append((coefficients(model, variables) != 0).sum())
        rows[label] = ({"variables": np.mean(used), "training_rmse": np.mean(errors)}
                       | validation_accuracy(folds, forecasts[label]))
    return pd.DataFrame.from_dict(rows, orient="index").loc[list(LABELS)].rename_axis("model"), forecasts


def display_accuracy(table: pd.DataFrame) -> pd.DataFrame:
    """The accuracy as formatted text, for the guide."""
    columns = {"variables": ("Variables", ".0f"), "training_rmse": ("Training error", ".3f"),
               "rmse": ("Validation error", ".3f"), "r_squared": ("$R^2$", ".2f"), "mae_points": ("Miss", ".1%")}
    shown = {heading: table[column].map(lambda value, style=style: as_text(value, style))
             for column, (heading, style) in columns.items()}
    return pd.DataFrame(shown).rename(index=LABELS).rename_axis(None)


def har_example(data: pd.DataFrame) -> pd.DataFrame:
    """The HAR forecast made in the evening of the example day, term by term, with the volatilities as they are."""
    series = daily_series(data)
    inputs = all_inputs(series)
    last = pd.Timestamp(config.VALIDATION["2018-2021"][0]) - pd.Timedelta(days=1)
    sample: Sample = make_sample(inputs, series, config.FIRST_DAY, last).only(HAR)
    intercept, slopes = unit_coefficients(fit(sample, LinearRegression()), sample.inputs.columns)
    values = inputs.loc[config.FORECAST_EXAMPLE_DAY, HAR]
    table = pd.DataFrame({"volatility": np.exp(values), "logarithm": values, "coefficient": slopes,
                          "product": slopes * values}).set_axis(["day", "week", "month"])
    table.loc["constant"] = [np.nan, np.nan, np.nan, intercept]
    return table.rename_axis("term")


def display_example(table: pd.DataFrame) -> pd.DataFrame:
    columns = {"volatility": ("Volatility", ".1%"), "logarithm": ("Logarithm", ".3f"),
               "coefficient": ("Coefficient", ".3f"), "product": ("Product", ".3f")}
    shown = {heading: table[column].map(lambda value, style=style: as_text(value, style))
             for column, (heading, style) in columns.items()}
    names = {"day": "Last day", "week": "Last 5 days", "month": "Last 22 days", "constant": "Constant"}
    return pd.DataFrame(shown).rename(index=names).rename_axis(None)


def on_forecast_day(values: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """The values indexed by the day they refer to, the one after the evening of the forecast."""
    following = pd.Series(days, index=days).shift(-1)
    return values.set_axis(pd.DatetimeIndex(following[values.index]))


def main(assets: dict[str, pd.DataFrame]) -> None:
    assets = before_test(assets)
    market, folds = assets[config.MARKET], validation_folds(assets)
    last = folds["2018-2021"]

    errors = {"ridge": average_errors("ridge", folds, "market"), "lasso": average_errors("lasso", folds, "market"),
              "lasso_pool": average_errors("lasso", folds, "pool")}
    for name, table in errors.items():
        save_csv(table, f"{name}_errors")
    penalties = {name: table["validation_rmse"].idxmin() for name, table in errors.items()}
    paths = {name: penalty_path(name, last.market, last.validation)[1] for name in ESTIMATORS}
    save_figure(penalty_paths({name: errors[name] for name in ESTIMATORS}, paths), "penalty_paths")

    table, forecasts = compare(folds, penalties)
    save_csv(table, "linear_accuracy")
    save_latex(display_accuracy(table), "linear_accuracy")

    strengths = {"chosen": penalties["lasso"], "strong": config.STRONG_LASSO_PENALTY}
    selection = pd.DataFrame({name: selection_frequency(market, penalty) for name, penalty in strengths.items()})
    save_csv(selection, "lasso_selection")
    save_figure(lasso_selection({"Penalty chosen on validation": selection.loc[LAGS, "chosen"],
                                 "Stronger penalty": selection.loc[LAGS, "strong"]}), "lasso_selection")

    sizes = training_size_errors(last)
    save_csv(sizes, "training_size")
    save_figure(training_size(sizes), "training_size")

    example = har_example(market)
    save_csv(example, "har_example")
    save_latex(display_example(example), "har_example")

    lines = {label: np.exp(on_forecast_day(last.logarithm(values), market.index)).loc[slice(*config.FORECAST_FIGURE)]
             for label, values in (("target", last.validation.target), ("har", forecasts["har"]["2018-2021"]),
                                   ("lasso", forecasts["lasso"]["2018-2021"]))}
    save_figure(forecast_history(lines["target"], {"HAR": (ACCENT, lines["har"]), "Lasso": (LINE, lines["lasso"])},
                                 "The start of the pandemic, forecast one day ahead (log scale)"), "linear_forecasts")

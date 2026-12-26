"""Boosted trees and neural network on the validation periods: choices, accuracy and what they have learned."""

from collections.abc import Callable
from itertools import product

import numpy as np
import pandas as pd

from volatility_forecasting import config
from volatility_forecasting.boosting import boosting_grid, fit_trees
from volatility_forecasting.data import before_test
from volatility_forecasting.evaluation import validation_accuracy
from volatility_forecasting.features import LAGS
from volatility_forecasting.folds import Fold, validation_folds
from volatility_forecasting.linear import ESTIMATORS, fit, predict
from volatility_forecasting.neural import Settings, Training, hidden_share, train_all
from volatility_forecasting.plotting import responses, save_figure, training_choices
from volatility_forecasting.tables import as_text, read_table, save_csv, save_latex

Runs = dict[str, list[Training]]  # validation period, then one network per seed
MODELS = {"lasso": "Lasso", "boosting": "Boosted trees", "network": "Neural network",
          "ensemble": "Average of ten networks"}
SOURCES = {"market": "S\\&P 500 only", "pool": "with the sectors"}
STEPS = {"first": "First network, 22 days of each series", "direct": "Direct link and decreasing steps",
         "variables": "Longer averages and calendar", "sectors": "Learning from the sectors too"}


def run_networks(folds: dict[str, Fold], source: str, settings: list[Settings],
                 variables: list[str] | None = None) -> list[Runs]:
    """For each settings, the networks of every period and seed, watched on the days of the market."""
    samples = {}
    for name, fold in folds.items():
        parts = [getattr(fold, source), fold.market, fold.validation]
        learning, market, validation = parts if variables is None else [part.only(variables) for part in parts]
        samples[name] = (learning, {"training": market, "validation": validation})
    trained = iter(train_all(samples, [(name, choice, seed) for choice in settings for name in folds
                                       for seed in config.SEEDS]))
    return [{name: [next(trained) for _ in config.SEEDS] for name in folds} for _ in settings]


def network_accuracy(folds: dict[str, Fold], runs: Runs) -> dict[str, dict[str, float]]:
    """Accuracy of a single network, averaged over the seeds and with its spread, and of the average forecast."""
    forecasts = {name: pd.DataFrame({seed: run.predict(fold.validation.inputs[run_variables(run, fold)])
                                     for seed, run in enumerate(runs[name])}) for name, fold in folds.items()}
    single = pd.DataFrame([validation_accuracy(folds, {name: table[seed] for name, table in forecasts.items()})
                           for seed in range(len(config.SEEDS))])
    return {"network": single.mean().to_dict() | {"spread": single["rmse"].std()},
            "ensemble": validation_accuracy(folds, {name: table.mean(axis=1) for name, table in forecasts.items()})}


def run_variables(run: Training, fold: Fold) -> list[str]:
    """All the variables, or only the days one by one for the networks that were trained on them."""
    variables = fold.validation.inputs.columns
    return LAGS if len(run.scaler.input_mean) == len(LAGS) else list(variables)


def network_grid(folds: dict[str, Fold], settings: list[Settings]) -> tuple[pd.DataFrame, dict[Settings, Runs]]:
    """Validation error, spread over the seeds and share of the hidden layers for each settings, and the networks."""
    networks = dict(zip(settings, run_networks(folds, "pool", settings)))
    rows = []
    for choice, runs in networks.items():
        result = network_accuracy(folds, runs)["network"]
        shares = [hidden_share(run, folds[name].validation.inputs) for name in folds for run in runs[name]]
        rows.append({"layers": "+".join(map(str, choice.hidden)), "penalty": choice.penalty,
                     "validation_rmse": result["rmse"], "spread": result["spread"], "hidden_share": np.mean(shares)})
    return pd.DataFrame(rows), networks


def lowest_error(grid: pd.DataFrame) -> pd.Series:
    """The combination with the lowest validation error among those whose hidden layers are at work."""
    active = grid[grid["hidden_share"] > config.SMALLEST_HIDDEN_SHARE]
    return active.loc[active["validation_rmse"].idxmin()]


def chosen_settings() -> Settings:
    row = lowest_error(read_table("network_grid"))
    return Settings(tuple(int(neurons) for neurons in row["layers"].split("+")), float(row["penalty"]),
                    config.NETWORK_EPOCHS)


def lasso_penalty(source: str) -> float:
    """The penalty chosen on the validation periods for the lasso that learns from the market alone or from the pool."""
    return read_table({"market": "lasso_errors", "pool": "lasso_pool_errors"}[source], "penalty")["validation_rmse"].idxmin()


def display_grid(grid: pd.DataFrame) -> pd.DataFrame:
    """Validation error and share of the hidden layers for every penalty, one pair of columns per size."""
    columns = {}
    for layers, rows in grid.set_index("penalty").groupby("layers", sort=False):
        columns[f"{layers.replace('+', ' and ')}: error"] = rows["validation_rmse"].map("{:.4f}".format)
        columns["hidden part" + " " * len(columns)] = rows["hidden_share"].map("{:.0%}".format)
    return pd.DataFrame(columns).rename(index=lambda penalty: f"$\\lambda = {penalty}$").rename_axis(None)


def simple_forecasts(folds: dict[str, Fold], trees: dict[str, pd.DataFrame]) -> dict[tuple[str, str], dict]:
    """Forecasts of lasso and boosted trees, each learning from the market alone or from the sectors too."""
    forecasts = {}
    for source in SOURCES:
        penalty = lasso_penalty(source)
        leaves = trees[source]["validation_rmse"].idxmin()
        lasso, boosting = {}, {}
        for name, fold in folds.items():
            sample, inputs = getattr(fold, source), fold.validation.inputs
            lasso[name] = predict(fit(sample, ESTIMATORS["lasso"](penalty)), inputs)
            model = fit_trees(sample, leaves, trees[source].loc[leaves, "trees"])
            boosting[name] = pd.Series(model.predict(inputs), index=inputs.index)
        forecasts["lasso", source], forecasts["boosting", source] = lasso, boosting
    return forecasts


def display_accuracy(table: pd.DataFrame) -> pd.DataFrame:
    columns = {name: (name.replace("-", "--"), ".4f") for name in config.VALIDATION} | {
        "rmse": ("Average", ".4f"), "r_squared": ("$R^2$", ".3f")}
    shown = pd.DataFrame({heading: table[column].map(lambda value, style=style: as_text(value, style))
                          for column, (heading, style) in columns.items()})
    return shown.set_axis([f"{MODELS[model]}, {SOURCES[source]}" for model, source in table.index])


def improvement_steps(folds: dict[str, Fold], market: dict[str, float], pool: dict[str, float],
                      accuracy: pd.DataFrame) -> pd.DataFrame:
    """Error of the network after each change, next to that of the lasso with the same information."""
    first, direct = (run_networks(folds, "market", [settings], LAGS)[0]
                     for settings in (Settings(**config.FIRST_NETWORK), Settings(**config.MARKET_NETWORK)))
    penalty = lasso_penalty("market")
    lasso = validation_accuracy(folds, {name: predict(fit(fold.market.only(LAGS), ESTIMATORS["lasso"](penalty)),
                                                      fold.validation.inputs[LAGS]) for name, fold in folds.items()})
    networks = [network_accuracy(folds, first)["network"], network_accuracy(folds, direct)["network"], market, pool]
    linear = [lasso["rmse"], lasso["rmse"], accuracy.loc[("lasso", "market"), "rmse"],
              accuracy.loc[("lasso", "pool"), "rmse"]]
    return pd.DataFrame({"network": [result["rmse"] for result in networks],
                         "spread": [result["spread"] for result in networks], "lasso": linear},
                        index=pd.Index(STEPS, name="step"))


def display_steps(table: pd.DataFrame) -> pd.DataFrame:
    columns = {"network": "Network", "spread": "Spread over seeds", "lasso": "Lasso"}
    return pd.DataFrame({heading: table[column].map("{:.4f}".format) for column, heading in columns.items()}).rename(
        index=STEPS).rename_axis(None)


def with_last_day(inputs: pd.DataFrame, name: str, value: float) -> pd.DataFrame:
    """The inputs with the VIX or the return of the last day set to a value, and the averages that contain it adjusted."""
    change = value - inputs[f"{name}_0"]
    if name == "vix":
        changed = {f"vix_mean_{days}": inputs[f"vix_mean_{days}"] + change / days for days in config.VIX_AVERAGES}
    else:
        changed = {f"return_sum_{days}": inputs[f"return_sum_{days}"] + change for days in config.RETURN_SUMS}
        changed["fall_0"] = min(value, 0.0)
    return inputs.assign(**{f"{name}_0": value}, **changed)


def response_curves(fold: Fold, market: pd.DataFrame, models: dict[str, Callable]) -> dict[str, pd.DataFrame]:
    """Average forecast over the validation days when the VIX or the return of the last day is set to a value."""
    inputs = fold.validation.inputs
    unit = market.loc[:inputs.index[0], "total_return"].std()  # the first forecast is made on the last day of learning
    curves = {}
    for name, to_natural in (("vix", np.exp), ("return", lambda value: value * unit)):
        values = np.linspace(*inputs[f"{name}_0"].quantile([0.01, 0.99]), 25)
        curves[name] = pd.DataFrame(
            {label: [float(np.exp(fold.logarithm(model(with_last_day(inputs, name, value))).mean())) for value in values]
             for label, model in models.items()}, index=to_natural(values))
    return curves


def main(assets: dict[str, pd.DataFrame]) -> None:
    assets = before_test(assets)
    folds = validation_folds(assets)
    last = folds["2018-2021"]

    trees = {source: boosting_grid(folds, source) for source in SOURCES}
    save_csv(pd.concat(trees, names=["source"]), "boosting_grid")
    grid, networks = network_grid(folds, [Settings(hidden, penalty, config.NETWORK_EPOCHS) for hidden, penalty
                                          in product(config.NETWORK_LAYERS, config.NETWORK_PENALTIES)])
    save_csv(grid.set_index("layers"), "network_grid")
    save_latex(display_grid(grid), "network_grid")
    settings = chosen_settings()

    results = {key: validation_accuracy(folds, forecast) for key, forecast in simple_forecasts(folds, trees).items()}
    market_runs = run_networks(folds, "market", [Settings(**config.MARKET_NETWORK)])[0]
    for source, runs in (("market", market_runs), ("pool", networks[settings])):
        results |= {(model, source): values for model, values in network_accuracy(folds, runs).items()}
    accuracy = pd.DataFrame.from_dict({key: results[key] for key in product(MODELS, SOURCES)}, orient="index")
    accuracy.index = pd.MultiIndex.from_tuples(accuracy.index, names=["model", "source"])
    save_csv(accuracy, "nonlinear_accuracy", decimals=8)  # the guide rounds these numbers again
    save_latex(display_accuracy(accuracy), "nonlinear_accuracy")

    steps = improvement_steps(folds, results["network", "market"], results["network", "pool"], accuracy)
    save_csv(steps, "network_steps")
    save_latex(display_steps(steps), "network_steps")

    penalty = lasso_penalty("pool")
    leaves = trees["pool"]["validation_rmse"].idxmin()
    linear, boosted = fit(last.pool, ESTIMATORS["lasso"](penalty)), fit_trees(last.pool, leaves,
                                                                              trees["pool"].loc[leaves, "trees"])
    chosen = networks[settings]["2018-2021"]
    curves = response_curves(last, assets[config.MARKET], {
        "Lasso": lambda inputs: predict(linear, inputs),
        "Boosted trees": lambda inputs: pd.Series(boosted.predict(inputs), index=inputs.index),
        "Neural network": lambda inputs: sum(run.predict(inputs) for run in chosen) / len(chosen)})
    save_csv(pd.concat(curves, names=["variable", "value"]), "responses")
    save_figure(responses(curves), "responses")

    illustrated = [Settings(settings.hidden, settings.penalty, config.ILLUSTRATED_EPOCHS, rate, decreasing=False)
                   for rate in config.ILLUSTRATED_RATES]
    free = Settings(settings.hidden, 0.0, config.UNRESTRAINED_EPOCHS, decreasing=False)
    sample = {"market": (last.market, {"training": last.market, "validation": last.validation})}
    histories = [last.scale * run.history for run in
                 train_all(sample, [("market", choice, config.SEEDS[0]) for choice in (*illustrated, free)])]
    save_csv(histories[-1], "training_without_restraint")
    save_figure(training_choices(dict(zip(config.ILLUSTRATED_RATES, histories)), histories[-1],
                                 [last.scale * run.history for run in chosen]), "training_choices")

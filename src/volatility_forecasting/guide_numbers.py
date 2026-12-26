"""Numbers quoted in the text of the guide, written as LaTeX commands."""

import numpy as np
import pandas as pd

from volatility_forecasting import config
from volatility_forecasting.data import load_table, measurement_noise
from volatility_forecasting.linear import stability_windows
from volatility_forecasting.neural import Network
from volatility_forecasting.nonlinear_overview import chosen_settings, lowest_error
from volatility_forecasting.recurrent_overview import recurrent_settings
from volatility_forecasting.tables import as_text, read_table

RANGES = list(config.RANGE_TICKERS.values())


def number(value: float, number_format: str) -> str:
    return as_text(value, number_format).replace("%", "\\%").replace("−", "$-$")


def long_date(day: pd.Timestamp) -> str:
    return f"{day.day} {day:%B %Y}"


def data_numbers(data: pd.DataFrame) -> dict[str, str]:
    known = data.loc[data.index < config.TEST[0]]
    volatility, vix = known["volatility"], known["vix"]
    ranges = load_table("market")[RANGES]
    real_estate = load_table("sectors")["range_XLRE"]
    disagreement = ranges.max(axis=1) > 1.5 * ranges.median(axis=1)
    return {
        "SampleStart": long_date(data.index[0]),
        "SampleEnd": long_date(data.index[-1]),
        "SampleDays": f"{len(data):,}",
        "MedianVolatility": number(volatility.median(), ".0%"),
        "LowerQuartile": number(volatility.quantile(0.25), ".0%"),
        "UpperQuartile": number(volatility.quantile(0.75), ".0%"),
        "AverageVolatility": number(volatility.mean(), ".0%"),
        "PeakVolatility": number(volatility.max(), ".0%"),
        "PeakDay": long_date(volatility.idxmax()),
        "CloseVolatility": number(known["total_return"].std() * np.sqrt(config.TRADING_DAYS_PER_YEAR), ".0%"),
        "AverageVix": number(100 * vix.mean(), ".0f"),
        "PeakVix": number(100 * data["vix"].max(), ".1f"),
        "PeakVixDay": long_date(data["vix"].idxmax()),
        "VixAbove": number((vix > volatility).mean(), ".0%"),
        "DisagreementDays": str(disagreement.sum()),
        "SilentDays": str(real_estate.loc[real_estate.first_valid_index():].isna().sum()),
    }


def example_numbers() -> dict[str, str]:
    """The day measured by hand."""
    day = load_table("market").loc[config.EXAMPLE_DAY, RANGES]
    middle, factor = day.median(), np.sqrt(4 * np.log(2))
    return {
        "ExampleDay": long_date(pd.Timestamp(config.EXAMPLE_DAY)),
        "ExampleSpy": number(day["range_spy"], ".2%"),
        "ExampleIvv": number(day["range_ivv"], ".2%"),
        "ExampleIndex": number(day["range_index"], ".2%"),
        "RangeFactor": number(factor, ".3f"),
        "ExampleDaily": number(middle / factor, ".2%"),
        "YearFactor": number(np.sqrt(config.TRADING_DAYS_PER_YEAR), ".1f"),
        "ExampleYearly": number(middle / factor * np.sqrt(config.TRADING_DAYS_PER_YEAR), ".0%"),
    }


def memory_numbers() -> dict[str, str]:
    past = read_table("autocorrelations", "lag")
    next_day = read_table("next_day_correlations", "variable")["correlation"]
    return {
        "MemoryDay": number(past.loc[1, "log_volatility"], ".2f"),
        "MemoryMonth": number(past.loc[config.MONTH_DAYS, "log_volatility"], ".2f"),
        "MemoryLast": number(past.loc[config.AUTOCORRELATION_LAGS, "log_volatility"], ".2f"),
        "MemoryLastDays": str(config.AUTOCORRELATION_LAGS),
        "ReturnMemory": number(past["total_return"].abs().max(), ".2f"),
        "NextDayVolatility": number(next_day["log_volatility"], ".2f"),
        "NextDayVix": number(next_day["log_vix"], ".2f"),
        "NextDayReturn": number(next_day["total_return"], ".2f"),
    }


def linear_numbers(data: pd.DataFrame) -> dict[str, str]:
    accuracy = read_table("linear_accuracy", "model")
    errors = accuracy["rmse"]
    sizes = read_table("training_size", "training_days")
    shortest = sizes.loc[config.TRAINING_SIZES[0]]
    selection = read_table("lasso_selection", "variable")
    strong = read_table("lasso_errors", "penalty").iloc[config.LASSO_PENALTIES.index(config.STRONG_LASSO_PENALTY)]
    windows = stability_windows()
    return {
        "TodayError": number(errors["today"], ".3f"),
        "HarError": number(errors["har"], ".3f"),
        "VolatilityLagsError": number(errors["volatility_lags"], ".3f"),
        "LagsError": number(errors["lags"], ".3f"),
        "OlsError": number(errors["ols"], ".3f"),
        "LassoError": number(errors["lasso"], ".3f"),
        "LassoPoolError": number(errors["lasso_pool"], ".3f"),
        "LassoVariables": number(accuracy.loc["lasso", "variables"], ".0f"),
        "LagVariables": number(accuracy.loc["lags", "variables"], ".0f"),
        "AllVariables": number(accuracy.loc["ols", "variables"], ".0f"),
        "OtherVariables": number(accuracy.loc["ols", "variables"] - 3, ".0f"),
        "NoiseError": number(measurement_noise(**config.NOISE_SIMULATION), ".2f"),
        "ShortDays": str(config.TRAINING_SIZES[0]),
        "ShortOlsTraining": number(shortest["ols_training"], ".2f"),
        "ShortOls": number(shortest["ols"], ".2f"),
        "ShortRidge": number(shortest["ridge"], ".2f"),
        "ShortLasso": number(shortest["lasso"], ".2f"),
        "TrainingRows": f"{sizes.index[-1]:,}",
        "RidgePenalty": number(read_table("ridge_errors", "penalty")["validation_rmse"].idxmin(), ".1f"),
        "StrongVariables": number(strong["variables"], ".0f"),
        "StrongError": number(strong["validation_rmse"], ".3f"),
        "AlwaysChosen": str((selection["chosen"] == 1).sum()),
        "AlwaysStrong": str((selection["strong"] == 1).sum()),
        "StabilityYears": str(config.STABILITY_WINDOW_YEARS),
        "StabilityWindows": str(len(windows)),
        "FirstWindow": f"{windows[0][0][:4]}--{windows[0][1][:4]}",
        "LastWindow": f"{windows[-1][0][:4]}--{windows[-1][1][:4]}",
        "VixNeighbours": number(np.log(data.loc[data.index < config.TEST[0], "vix"]).autocorr(), ".2f"),
    }


def network_numbers() -> dict[str, str]:
    grid = read_table("network_grid")
    chosen, lowest = lowest_error(grid), grid.loc[grid["validation_rmse"].idxmin()]
    variables = int(read_table("linear_accuracy", "model").loc["ols", "variables"])
    network = Network(variables, chosen_settings())
    errors = read_table("nonlinear_accuracy").set_index(["model", "source"])["rmse"]
    trees = read_table("boosting_grid")
    trees = trees[trees["source"] == "pool"]
    best_trees = trees.loc[trees["validation_rmse"].idxmin()]
    free = read_table("training_without_restraint", "epoch")
    ways = read_table("landscape_facts", "seed")
    steps = read_table("network_steps", "step")
    gaps = steps["network"] - steps["lasso"]
    return {
        "NetworkWeights": f"{sum(values.numel() for values in network.parameters()):,}",
        "NetworkPenalty": f"{chosen['penalty']:g}",
        "NetworkShare": number(chosen["hidden_share"], ".0%"),
        "NetworkError": number(errors["network", "pool"], ".4f"),
        "EnsembleError": number(errors["ensemble", "pool"], ".4f"),
        "LinearNetworkPenalty": f"{lowest['penalty']:g}",
        "LinearNetworkError": number(lowest["validation_rmse"], ".4f"),
        "LinearNetworkShare": number(lowest["hidden_share"], ".0%"),
        "PoolLassoError": number(errors["lasso", "pool"], ".4f"),
        "FirstGap": number(gaps.iloc[0], ".3f"),
        "LastGap": number(gaps.iloc[-1], ".3f"),
        "TreesError": number(errors["boosting", "pool"], ".4f"),
        "TreesNumber": f"{best_trees['trees']:,}",
        "TreesLeaves": str(best_trees["leaves"]),
        "Seeds": str(len(config.SEEDS)),
        "Epochs": str(config.NETWORK_EPOCHS),
        "FirstEpochs": str(config.FIRST_NETWORK["epochs"]),
        "MarketEpochs": str(config.MARKET_NETWORK["epochs"]),
        "MarketPenalty": f"{config.MARKET_NETWORK['penalty']:g}",
        "BatchDays": str(config.BATCH_DAYS),
        "Runs": str(len(grid) * len(config.SEEDS) * len(config.VALIDATION)),
        "FreeEpochs": str(config.UNRESTRAINED_EPOCHS),
        "FreeTraining": number(free["training"].iloc[-1], ".2f"),
        "FreeValidation": number(free["validation"].iloc[-1], ".2f"),
        "FreeLowest": number(free["validation"].min(), ".2f"),
        "PlaneLowest": number(ways["share_on_plane"].min(), ".0%"),
        "PlaneHighest": number(ways["share_on_plane"].max(), ".0%"),
        "EndLowest": number(ways["training"].min(), ".3f"),
        "EndHighest": number(ways["training"].max(), ".3f"),
        "RidgeBefore": number(ways["between_before"].max(), ".3f"),
        "RidgeAfter": number(ways["between_after"].max(), ".3f"),
        "WaysBest": number(ways["validation"].min(), ".4f"),
        "WaysWorst": number(ways["validation"].max(), ".4f"),
    }


def recurrent_numbers() -> dict[str, str]:
    grid = read_table("recurrent_grid")
    chosen = lowest_error(grid)
    weaker = lowest_error(grid[grid["penalty"] < chosen["penalty"]])
    errors = read_table("recurrent_accuracy", "model")["rmse"]
    variables = int(read_table("linear_accuracy", "model").loc["ols", "variables"])
    return {
        "LstmUnits": str(int(chosen["layers"])),
        "LstmPenalty": f"{chosen['penalty']:g}",
        "LstmShare": number(chosen["hidden_share"], ".0%"),
        "LstmWeights": f"{sum(values.numel() for values in Network(variables, recurrent_settings(chosen)).parameters()):,}",
        "LstmError": number(errors["lstm"], ".4f"),
        "LstmEnsembleError": number(errors["lstm_ensemble"], ".4f"),
        "LstmWeakerPenalty": f"{weaker['penalty']:g}",
        "LstmWeakerShare": number(weaker["hidden_share"], ".0%"),
        "LstmWeakerError": number(weaker["validation_rmse"], ".4f"),
        "LstmRuns": str(len(grid) * len(config.SEEDS) * len(config.VALIDATION)),
    }


def test_numbers() -> dict[str, str]:
    table = read_table("test_accuracy", "model")
    errors, rivals = table["rmse"], table.loc[["boosting", "network", "lstm"]]
    return {f"Test{name}": number(errors[model], ".4f") for name, model in (
        ("Har", "har"), ("Lasso", "lasso"), ("Trees", "boosting"), ("Lstm", "lstm"))} | {
        "TestDays": f"{len(read_table('test_forecasts')):,}",
        "TestGain": number(1 - errors["lasso"] / errors["har"], ".0%"),
        "TestHarStatistic": number(table.loc["lasso", "statistic_har"], ".1f"),
        "TestLowestP": number(rivals["p_value_lasso"].min(), ".2f"),
        "TestHighestP": number(rivals["p_value_lasso"].max(), ".2f"),
        "TestFactor": number(np.exp(errors["lasso"]), ".2f"),
    }


def forecast_example_numbers(data: pd.DataFrame) -> dict[str, str]:
    """The HAR forecast followed by hand."""
    table = read_table("har_example", "term")
    day = pd.Timestamp(config.FORECAST_EXAMPLE_DAY)
    following = data.loc[day:].iloc[1]
    total = table["product"].sum()
    return {
        "ForecastDay": long_date(day),
        "ForecastTarget": long_date(following.name),
        "ForecastSum": number(total, ".3f"),
        "ForecastValue": number(np.exp(total), ".1%"),
        "ForecastActual": number(following["volatility"], ".1%"),
        "HarDay": number(table.loc["day", "coefficient"], ".2f"),
        "HarWeek": number(table.loc["week", "coefficient"], ".2f"),
        "HarMonth": number(table.loc["month", "coefficient"], ".2f"),
    }


def main(assets: dict[str, pd.DataFrame]) -> None:
    data = assets[config.MARKET]
    numbers = (data_numbers(data) | example_numbers() | memory_numbers() | linear_numbers(data)
               | forecast_example_numbers(data) | network_numbers() | recurrent_numbers()
               | test_numbers())
    lines = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in numbers.items()]
    config.GUIDE_NUMBERS.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

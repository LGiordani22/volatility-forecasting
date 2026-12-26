"""Linear models: estimation, choice of the penalty, stability of the selection and role of the training sample."""

import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from volatility_forecasting import config
from volatility_forecasting.evaluation import rmse
from volatility_forecasting.features import HAR, Sample, all_inputs, daily_series, make_sample
from volatility_forecasting.folds import Fold

ESTIMATORS = {"ridge": Ridge, "lasso": lambda alpha: Lasso(alpha, precompute=True, max_iter=100_000)}
PENALTIES = {"ridge": config.RIDGE_PENALTIES, "lasso": config.LASSO_PENALTIES}


def fit(sample: Sample, estimator: object) -> Pipeline:
    """The estimator on inputs standardized with the mean and the standard deviation of the sample."""
    return make_pipeline(StandardScaler(), estimator).fit(sample.inputs, sample.target)


def predict(model: Pipeline, inputs: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(inputs), index=inputs.index)


def sample_error(model: Pipeline, sample: Sample) -> float:
    return rmse(sample.target, predict(model, sample.inputs))


def coefficients(model: Pipeline, names: pd.Index) -> pd.Series:
    """Effect on the forecast of one standard deviation of each input."""
    return pd.Series(model[-1].coef_, index=names)


def unit_coefficients(model: Pipeline, names: pd.Index) -> tuple[float, pd.Series]:
    """Intercept and coefficients on the original inputs, before the standardization."""
    slopes = coefficients(model, names) / model[0].scale_
    return float(model[-1].intercept_ - (slopes * model[0].mean_).sum()), slopes


def penalty_path(name: str, training: Sample, validation: Sample) -> tuple[pd.DataFrame, pd.DataFrame]:
    """For each penalty: errors on the two samples with the number of variables used, and the coefficients."""
    errors, paths = {}, {}
    for penalty in PENALTIES[name]:
        model = fit(training, ESTIMATORS[name](penalty))
        paths[penalty] = coefficients(model, training.inputs.columns)
        errors[penalty] = {
            "training_rmse": sample_error(model, training),
            "validation_rmse": sample_error(model, validation),
            "variables": int((paths[penalty] != 0).sum()),
        }
    return (pd.DataFrame.from_dict(errors, orient="index").rename_axis("penalty"),
            pd.DataFrame.from_dict(paths, orient="index").rename_axis("penalty"))


def average_errors(name: str, folds: dict[str, Fold], source: str) -> pd.DataFrame:
    """Errors and variables of each penalty, averaged over the validation periods; source: market or pool."""
    tables = []
    for fold in folds.values():
        errors = penalty_path(name, getattr(fold, source), fold.validation)[0]
        errors[["training_rmse", "validation_rmse"]] *= fold.scale
        tables.append(errors)
    return sum(tables) / len(tables)


def training_size_errors(fold: Fold) -> pd.DataFrame:
    """Errors with the most recent days of the market only; each penalty is the best one on the validation period."""
    rows = {}
    for days in (*config.TRAINING_SIZES, len(fold.market.target)):
        recent = last_days(fold.market, days)
        least_squares = fit(recent, LinearRegression())
        rows[days] = {
            "har": sample_error(fit(recent.only(HAR), LinearRegression()), fold.validation.only(HAR)),
            "ols": sample_error(least_squares, fold.validation),
            "ols_training": sample_error(least_squares, recent),
        } | {name: penalty_path(name, recent, fold.validation)[0]["validation_rmse"].min() for name in ESTIMATORS}
    return fold.scale * pd.DataFrame.from_dict(rows, orient="index").rename_axis("training_days")


def last_days(sample: Sample, days: int) -> Sample:
    return Sample(sample.inputs.tail(days), sample.target.tail(days))


def stability_windows() -> list[tuple[str, str]]:
    """Consecutive windows of config.STABILITY_WINDOW_YEARS years, one starting every year, all before the test period."""
    first, end = pd.Timestamp(config.FIRST_DAY).year, pd.Timestamp(config.TEST[0]).year
    return [(f"{year}-01-01", f"{year + config.STABILITY_WINDOW_YEARS - 1}-12-31")
            for year in range(first, end - config.STABILITY_WINDOW_YEARS + 1)]


def selection_frequency(data: pd.DataFrame, penalty: float) -> pd.Series:
    """Share of the windows in which the lasso keeps each variable, at a given penalty."""
    series = daily_series(data)
    series["volatility"] = (series["volatility"] - series["volatility"].mean()) / series["volatility"].std()
    inputs = all_inputs(series)
    chosen = [coefficients(fit(make_sample(inputs, series, *window), ESTIMATORS["lasso"](penalty)), inputs.columns) != 0
              for window in stability_windows()]
    return pd.concat(chosen, axis=1).mean(axis=1).rename("share_of_windows").rename_axis("variable")

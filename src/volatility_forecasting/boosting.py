"""Gradient boosting: many small regression trees, each correcting the errors left by the previous ones."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from volatility_forecasting import config
from volatility_forecasting.evaluation import rmse
from volatility_forecasting.features import Sample
from volatility_forecasting.folds import Fold


def fit_trees(sample: Sample, leaves: int, trees: int) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(learning_rate=config.BOOSTING_RATE, max_iter=trees, max_leaf_nodes=leaves,
                                          min_samples_leaf=config.BOOSTING_LEAF_DAYS, early_stopping=False)
    return model.fit(sample.inputs, sample.target)


def tree_errors(fold: Fold, source: str, leaves: int) -> pd.Series:
    """Validation error after each tree; source: market or pool."""
    model = fit_trees(getattr(fold, source), leaves, config.BOOSTING_MAX_TREES)
    errors = [fold.scale * rmse(fold.validation.target, forecast)
              for forecast in model.staged_predict(fold.validation.inputs)]
    return pd.Series(errors, index=pd.RangeIndex(1, len(errors) + 1, name="trees"))


def boosting_grid(folds: dict[str, Fold], source: str) -> pd.DataFrame:
    """For each size of the trees, the number of trees with the lowest error averaged over the periods."""
    rows = {}
    for leaves in config.BOOSTING_LEAVES:
        errors = sum(tree_errors(fold, source, leaves) for fold in folds.values()) / len(folds)
        rows[leaves] = {"trees": errors.idxmin(), "validation_rmse": errors.min()}
    return pd.DataFrame.from_dict(rows, orient="index").astype({"trees": int}).rename_axis("leaves")

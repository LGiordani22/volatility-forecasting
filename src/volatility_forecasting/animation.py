"""Several trainings of the chosen network: the way down the loss surface and the forecasts that improve with it."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from volatility_forecasting import config
from volatility_forecasting.data import before_test
from volatility_forecasting.folds import Fold, validation_folds
from volatility_forecasting.landscape import (Landscape, loss_landscape, losses, matched_paths, network_with,
                                              share_on_plane)
from volatility_forecasting.linear_overview import on_forecast_day
from volatility_forecasting.neural import Settings, Training, recorded_steps, train
from volatility_forecasting.nonlinear_overview import chosen_settings
from volatility_forecasting.plotting import loss_map, save_figure
from volatility_forecasting.tables import save_csv

PAGE_TEMPLATE = Path(__file__).with_name("trainings.html")


def landscape_facts(landscape: Landscape, runs: list[Training], paths: list[np.ndarray], settings: Settings,
                    fold: Fold) -> pd.DataFrame:
    """One row per training: errors at the end, share of the movement on the plane, and what lies between two ends.

    training:   RMSE on the training days of all the assets, relative to the usual variation of each
    on_plane:   the same at the closest point of the plane, which is where the ball is drawn
    validation: RMSE on the validation days, in the logarithm of volatility
    between_*:  highest training error on the straight line to the end of the first training, before and after giving
                the neurons of the two networks the same numbers
    """
    scaler = runs[0].scaler
    data = scaler.inputs(fold.pool.inputs), scaler.target(fold.pool.target)

    def highest(end: np.ndarray) -> float:
        return float(np.sqrt(losses(np.linspace(paths[0][-1], end, 11), settings, *data)).max())

    rows = [{"training": np.sqrt(losses(path[-1:], settings, *data))[0], "on_plane": np.sqrt(height[-1]),
             "validation": run.history["validation"].iloc[-1] * fold.scale,
             "share_on_plane": share_on_plane(landscape.plane, path),
             "between_before": highest(run.path[-1]), "between_after": highest(path[-1])}
            for run, path, height in zip(runs, paths, landscape.heights)]
    return pd.DataFrame(rows, index=pd.Index(config.LANDSCAPE_SEEDS, name="seed"))


def animation_data(landscape: Landscape, runs: list[Training], paths: list[np.ndarray], settings: Settings,
                   fold: Fold, days: pd.DatetimeIndex) -> dict:
    """What the page draws: the surface, the paths and the forecasts at every moment."""
    steps = recorded_steps(settings.epochs * -(-len(fold.pool.target) // config.BATCH_DAYS))
    window = slice(*config.FORECAST_FIGURE)
    target = np.exp(fold.logarithm(on_forecast_day(fold.validation.target, days))).loc[window]
    inputs = fold.validation.inputs.set_axis(on_forecast_day(fold.validation.target, days).index).loc[window]
    trainings = []
    for run, path, position, height in zip(runs, paths, landscape.paths, landscape.heights):
        scaled = run.scaler.inputs(inputs)
        forecasts = [network_with(row, scaled.shape[1], settings)(scaled).detach().numpy() for row in path]
        values = [np.exp(fold.logarithm(run.scaler.target_mean + run.scaler.target_scale * output)) for output in forecasts]
        trainings.append({"x": position[:, 0].round(4).tolist(), "y": position[:, 1].round(4).tolist(),
                          "error": np.sqrt(height).round(4).tolist(),
                          "validation": round(float(run.history["validation"].iloc[-1] * fold.scale), 4),
                          "forecasts": np.array(values).round(4).tolist()})
    return {"x": landscape.x.round(4).tolist(), "y": landscape.y.round(4).tolist(),
            "error": np.sqrt(landscape.surface).round(4).tolist(),
            "epochs": (steps / steps[-1] * settings.epochs).round(3).tolist(),
            "days": [str(day.date()) for day in target.index], "volatility": target.round(4).tolist(),
            "trainings": trainings}


def save_page(data: dict) -> None:
    """A page that opens in any browser without a connection: the template with the data written inside."""
    config.ANIMATIONS_DIR.mkdir(parents=True, exist_ok=True)
    page = PAGE_TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/", f"window.TRAININGS = {json.dumps(data)};")
    (config.ANIMATIONS_DIR / "trainings.html").write_text(page, encoding="utf-8", newline="\n")


def main(assets: dict[str, pd.DataFrame]) -> None:
    assets = before_test(assets)
    fold, settings = validation_folds(assets)["2018-2021"], chosen_settings()
    runs = [train(fold.pool, settings, seed, {"validation": fold.validation}, record=True)
            for seed in config.LANDSCAPE_SEEDS]
    paths = matched_paths(runs, settings)
    landscape = loss_landscape(runs, paths, settings, fold.pool)
    save_csv(landscape_facts(landscape, runs, paths, settings, fold), "landscape_facts")
    best = int(np.argmin([run.history["validation"].iloc[-1] for run in runs]))
    save_figure(loss_map(landscape.x, landscape.y, np.sqrt(landscape.surface), landscape.paths,
                         [np.sqrt(height) for height in landscape.heights], best), "loss_map")
    save_page(animation_data(landscape, runs, paths, settings, fold, assets[config.MARKET].index))

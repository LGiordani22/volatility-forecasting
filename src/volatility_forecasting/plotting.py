"""Figures: shared style and export."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.dates import DateFormatter, MonthLocator
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter, StrMethodFormatter
from scipy.interpolate import RectBivariateSpline

from volatility_forecasting import config

LINE = "#257de0"
ACCENT = "#f47230"
REFERENCE = "#8c8c8c"
SECONDARY = "#00a383"
NEUTRAL = "#dcdcdc"
SHADE = "#f2f2f2"
TEXT = "#191919"
TEXT_SECONDARY = "#4d4d4d"
FIGURE_DPI = 200

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "text.color": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 22,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.edgecolor": "#7a7a7a",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "xtick.color": "#7a7a7a",
    "ytick.color": "#7a7a7a",
    "xtick.labelcolor": TEXT,
    "ytick.labelcolor": TEXT,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.frameon": False,
    "legend.fontsize": 11,
    "lines.solid_capstyle": "round",
    "pdf.fonttype": 42,
})


def save_figure(figure: plt.Figure, name: str) -> None:
    """Write the figure as PDF and PNG, without the creation date so that equal figures give equal files."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(config.FIGURES_DIR / f"{name}.pdf", dpi=FIGURE_DPI, metadata={"CreationDate": None})
    figure.savefig(config.FIGURES_DIR / f"{name}.png", dpi=FIGURE_DPI)
    plt.close(figure)


def volatility_history(volatility: pd.Series) -> plt.Figure:
    """Volatility of every day and its average over a month, log scale, with the three periods."""
    figure, axis = plt.subplots(figsize=(10, 4.8))
    axis.plot(volatility.index, volatility, color=LINE, lw=0.5, alpha=0.45, label="Each day")
    axis.plot(volatility.index, volatility.rolling(config.MONTH_DAYS).mean(), color=ACCENT, lw=1.8,
              label=f"Average of the last {config.MONTH_DAYS} days")
    axis.set_yscale("log")
    axis.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1]))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.set_xlim(volatility.index[0], volatility.index[-1])
    parts = {"Learning only": config.PERIODS["2000-2009"],
             "Validation, three periods": (config.VALIDATION["2010-2013"][0], config.VALIDATION["2018-2021"][1]),
             "Test": config.TEST}
    for name, (start, end) in parts.items():
        if name.startswith("Validation"):
            axis.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=SHADE, zorder=0)
            for later, _ in list(config.VALIDATION.values())[1:]:
                axis.axvline(pd.Timestamp(later), color="white", lw=2.0, zorder=0)
        axis.annotate(name, (pd.Timestamp(start), 0.02), xycoords=("data", "axes fraction"), xytext=(6, 0),
                      textcoords="offset points", color=TEXT_SECONDARY)
    axis.set_title("Volatility of the S&P 500, per year (log scale)", fontsize=14, pad=32)
    axis.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=2)
    figure.tight_layout()
    return figure


def memory(autocorrelations: pd.DataFrame, days: int) -> plt.Figure:
    """Correlation of volatility and of returns with their own past, against the 95% band of unrelated days."""
    figure, axis = plt.subplots(figsize=(8.5, 4.4))
    band = 1.96 / np.sqrt(days)
    axis.axhspan(-band, band, color="#e6e6e6", lw=0)
    for column, color, label in (("log_volatility", LINE, "Volatility (logarithm)"),
                                 ("total_return", ACCENT, "Return")):
        values = autocorrelations[column]
        axis.plot(values.index, values, color=color, lw=2.0)
        axis.annotate(label, (values.index[-1], values.iloc[-1]), xytext=(0, 14), textcoords="offset points",
                      ha="right", fontweight="bold")
    axis.set_xlim(1, config.AUTOCORRELATION_LAGS)
    axis.set_ylim(-0.15, 0.8)
    axis.xaxis.set_major_locator(FixedLocator([1, 5, 10, 22, 40, 60]))
    axis.set_xlabel("Days between the two values")
    axis.set_title("Correlation with the past, 2000–2021", fontsize=14)
    _panel_note(axis, "Grey band: where 95% of the values would fall if the days were unrelated")
    figure.tight_layout()
    return figure


def volatility_distribution(volatility: pd.Series) -> plt.Figure:
    """Histogram of volatility on the natural scale and on the logarithmic one."""
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), sharey=True)
    edges = (np.linspace(0, 1, 51), np.geomspace(0.01, 1, 51))
    titles = ("Volatility", "Volatility, log scale")
    notes = ("A few extreme days stretch the scale", "The days are spread evenly around the center")
    for axis, bins, title, note in zip(axes, edges, titles, notes):
        axis.hist(volatility, bins=bins, color=LINE, edgecolor="white", lw=0.6)
        axis.set_title(title)
        _panel_note(axis, note)
    axes[1].set_xscale("log")
    axes[1].xaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1]))
    axes[1].xaxis.set_minor_locator(NullLocator())
    for axis in axes:
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("Days")
    figure.tight_layout(w_pad=3)
    return figure


def penalty_paths(errors: dict[str, pd.DataFrame], paths: dict[str, pd.DataFrame]) -> plt.Figure:
    """Coefficients above and errors below as the penalty grows, for each penalized model."""
    figure, axes = plt.subplots(2, len(paths), figsize=(10, 7.2), sharex="col", sharey="row",
                                height_ratios=(1.25, 1))
    highlighted = {"vix_0": (ACCENT, "VIX today"), "volatility_0": (LINE, "Volatility today"),
                   "return_0": (SECONDARY, "Return today")}
    for column, (name, path) in enumerate(paths.items()):
        upper, lower = axes[:, column]
        upper.plot(path.index, path.drop(columns=list(highlighted)), color=NEUTRAL, lw=0.8)
        for variable, (color, label) in highlighted.items():
            upper.plot(path.index, path[variable], color=color, lw=2.2, label=label)
        upper.set_title(f"{name.capitalize()}: coefficients", pad=8)
        lower.plot(errors[name].index, errors[name]["training_rmse"], color=LINE, lw=2.0, label="Training")
        lower.plot(errors[name].index, errors[name]["validation_rmse"], color=ACCENT, lw=2.0, label="Validation")
        best = errors[name]["validation_rmse"].idxmin()
        lower.plot(best, errors[name].loc[best, "validation_rmse"], "o", color=ACCENT, ms=8, mec="white", mew=1.5)
        lower.set_title(f"{name.capitalize()}: error", pad=8)
        lower.set_xlabel("Penalty (log scale)")
        for axis in (upper, lower):
            axis.axvline(best, color=REFERENCE, lw=1.0, ls=(0, (4, 3)), zorder=0)
            axis.set_xscale("log")
            axis.set_xlim(path.index[0], path.index[-1])
    axes[0, 0].legend(loc="upper right")
    axes[1, 0].legend(loc="upper center")
    figure.tight_layout(h_pad=1.5, w_pad=2.5)
    return figure


def lasso_selection(frequencies: dict[str, pd.Series]) -> plt.Figure:
    """Share of the training windows in which each lag of each series is kept, one panel per penalty."""
    figure, axes = plt.subplots(len(frequencies), 1, figsize=(10, 5.6), sharex=True)
    colors = LinearSegmentedColormap.from_list("share", ["#f4f4f4", LINE])
    labels = {"volatility": "Volatility", "vix": "VIX", "return": "Return", "fall": "Fall"}
    for axis, (title, shares) in zip(axes, frequencies.items()):
        names = shares.index.str.rsplit("_", n=1)
        table = pd.Series(shares.to_numpy(), index=pd.MultiIndex.from_tuples([(name, int(lag)) for name, lag in names]))
        image = axis.pcolormesh(table.unstack().loc[list(labels)], cmap=colors, vmin=0, vmax=1, edgecolor="white",
                                lw=1.5)
        axis.set_yticks(np.arange(len(labels)) + 0.5, labels.values())
        axis.set_xticks(np.arange(config.LAGS) + 0.5, range(config.LAGS))
        axis.invert_yaxis()
        axis.tick_params(length=0)
        axis.grid(False)
        axis.spines[["left", "bottom"]].set_visible(False)
        axis.set_title(title, pad=10)
    axes[-1].set_xlabel("Days before the evening of the forecast")
    figure.tight_layout(h_pad=1.8, rect=(0, 0, 0.93, 1))
    bar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.02, format=PercentFormatter(1, decimals=0))
    bar.outline.set_visible(False)
    bar.set_label("Share of windows", color=TEXT_SECONDARY)
    return figure


def training_size(errors: pd.DataFrame) -> plt.Figure:
    """Validation error of each model against the days used to estimate it, with the training error of least squares."""
    figure, axis = plt.subplots(figsize=(9, 4.8))
    lines = {"ols": (ACCENT, "-", "Least squares"), "ols_training": (ACCENT, (0, (2, 2)), "Least squares, training"),
             "ridge": (LINE, "-", "Ridge"), "lasso": (SECONDARY, "-", "Lasso"), "har": (REFERENCE, "-", "HAR")}
    for name, (color, style, label) in lines.items():
        axis.plot(errors.index, errors[name], color=color, ls=style, lw=2.0, marker="o", ms=5, label=label)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.xaxis.set_major_locator(FixedLocator(errors.index))
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2]))
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_xlabel("Days used for the estimation")
    axis.set_title("Error on validation days (log scale)", fontsize=14)
    _panel_note(axis, "Dashed line: error of least squares on the days it was estimated on")
    axis.legend(loc="upper right")
    figure.tight_layout()
    return figure


def forecast_history(target: pd.Series, forecasts: dict[str, tuple[str, pd.Series]], title: str) -> plt.Figure:
    """Volatility of each day against the forecasts made the evening before; forecasts: label, then color and values."""
    figure, axis = plt.subplots(figsize=(10, 4.8))
    axis.plot(target.index, target, "o", color=REFERENCE, ms=3.5, alpha=0.7, label="What happened")
    for label, (color, values) in forecasts.items():
        axis.plot(values.index, values, color=color, lw=2.0, label=label)
    axis.set_yscale("log")
    axis.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1]))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.xaxis.set_major_locator(MonthLocator())
    axis.xaxis.set_major_formatter(DateFormatter("%b %Y"))
    axis.set_title(title, fontsize=14, pad=32)
    axis.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=len(forecasts) + 1)
    figure.tight_layout()
    return figure


def error_gains(gains: pd.DataFrame) -> plt.Figure:
    """Squared error saved by each model with respect to HAR, summed from the first day of the test."""
    figure, axis = plt.subplots(figsize=(10, 4.8))
    for (label, values), color in zip(gains.items(), (LINE, REFERENCE, SECONDARY, ACCENT)):
        axis.plot(values.index, values, color=color, lw=2.0, label=label)
    axis.axhline(0, color=TEXT_SECONDARY, lw=0.9)
    axis.set_xlim(gains.index[0], gains.index[-1])
    axis.set_title("Squared error saved with respect to HAR, summed day by day", fontsize=14, pad=32)
    axis.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=4)
    figure.tight_layout()
    return figure


def training_choices(rates: dict[float, pd.DataFrame], free: pd.DataFrame, chosen: list[pd.DataFrame]) -> plt.Figure:
    """Error after each epoch on the last validation period and on the days before it: three learning rates, a training
    without restraint and the chosen network."""
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    for (rate, history), color in zip(rates.items(), (REFERENCE, LINE, SECONDARY)):
        axes[0].plot(history.index, history["validation"], color=color, lw=2.0, label=np.format_float_positional(rate))
    axes[0].legend(title="Learning rate", loc="upper right", alignment="left", frameon=True, facecolor="white",
                   edgecolor="none", framealpha=0.9)
    axes[0].set_title("The size of the steps")
    _panel_note(axes[0], "Error on the validation days, 2018–2021")
    axes[1].plot(free.index, free["training"], color=LINE, lw=2.0, label="Training, 2000–2017")
    axes[1].plot(free.index, free["validation"], color=ACCENT, lw=2.0, label="Validation, 2018–2021")
    axes[1].legend(loc="upper right")
    axes[1].set_title("Without restraint")
    _panel_note(axes[1], "No penalty, many epochs, S&P 500 only")
    for history in chosen:
        axes[2].plot(history.index, history["training"], color=LINE, lw=1.0, alpha=0.6)
        axes[2].plot(history.index, history["validation"], color=ACCENT, lw=1.0, alpha=0.6)
    axes[2].set_title("The chosen network")
    _panel_note(axes[2], f"{len(chosen)} networks with different random starts")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_xlim(left=0)
        axis.set_ylim(0.1, 0.8)
    figure.tight_layout(w_pad=2.0)
    return figure


def responses(curves: dict[str, pd.DataFrame]) -> plt.Figure:
    """Average forecast of each model as one variable of the last day changes and the others stay as they were."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    titles = {"vix": "VIX today", "return": "Return today"}
    for axis, (name, table) in zip(axes, curves.items()):
        for (model, values), color in zip(table.items(), (REFERENCE, SECONDARY, LINE)):
            axis.plot(table.index, values, color=color, lw=2.2, label=model)
        axis.set_title(titles[name], pad=10)
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set_xlim(table.index[0], table.index[-1])
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("Forecast for tomorrow")
    axes[0].legend(loc="upper left")
    figure.tight_layout(w_pad=2.5)
    return figure


def loss_map(x: np.ndarray, y: np.ndarray, errors: np.ndarray, paths: list[np.ndarray], path_errors: list[np.ndarray],
             best: int) -> plt.Figure:
    """The loss surface in relief, with the way of every training; the best one on validation is highlighted."""
    def height(values: np.ndarray) -> np.ndarray:
        """Logarithm of the error, from 0 at the lowest point of the surface to 1 at the highest."""
        return np.log(values / errors.min()) / np.log(errors.max() / errors.min())

    across, along = np.linspace(x[0], x[-1], 181), np.linspace(y[0], y[-1], 181)
    surface = RectBivariateSpline(y, x, height(errors))(along, across).clip(0, 1)
    mesh = np.meshgrid(across, along)
    colors = LinearSegmentedColormap.from_list("height", ["#123a7a", LINE, "#7db4f0", "#cfe2f8", "#fbe3d6", "#f7b08a"])
    figure = plt.figure(figsize=(8.5, 5.6))
    axis = figure.add_axes((-0.12, -0.24, 1.24, 1.26), projection="3d", computed_zorder=False)
    axis.set_box_aspect((1.55, 1.1, 0.62), zoom=1.12)
    # The power gives the valley, where the trainings end, a larger part of the colors.
    axis.plot_surface(*mesh, surface, facecolors=colors(surface ** 0.6), rstride=1, cstride=1, linewidth=0,
                      antialiased=False, shade=False, rasterized=True)
    axis.contour(*mesh, surface, levels=np.linspace(0, 1, 20)[1:-1], colors="white", linewidths=0.7, alpha=0.75)
    for number, (path, path_error) in enumerate(zip(paths, path_errors)):
        color, width, order = (ACCENT, 2.8, 20) if number == best else ("#0b2347", 1.6, 10)
        way = np.column_stack([path, height(path_error) + 0.01])  # just above the surface
        axis.plot(*way.T, color="white", lw=width + 1.4, zorder=order)
        axis.plot(*way.T, color=color, lw=width, zorder=order + 1)
        axis.plot(*way[:1].T, "o", color="white", ms=6, mec=color, mew=1.6, zorder=order + 2)
        axis.plot(*way[-1:].T, "o", color=color, ms=8.5, mec="white", mew=1.2, zorder=order + 3)
    axis.view_init(elev=38, azim=-68)
    axis.set_axis_off()
    figure.text(0.03, 0.945, "Six trainings of the same network", fontsize=14, fontweight="bold")
    figure.text(0.03, 0.905, "Height: error on the training days. Empty dots: random starts. Orange: lowest validation error",
                fontsize=10, color=TEXT_SECONDARY)
    return figure


def _panel_note(axis: plt.Axes, text: str) -> None:
    """Line of secondary text between the title and the plot."""
    axis.text(0, 1.025, text, transform=axis.transAxes, color=TEXT_SECONDARY, fontsize=10)

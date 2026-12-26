"""Animated figures in GIF format: the forecasts of the test, day by day, against what then happened."""

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import DateFormatter, MonthLocator, date2num
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter
from PIL import Image

from volatility_forecasting import config
from volatility_forecasting.plotting import ACCENT, LINE, REFERENCE, SECONDARY, TEXT_SECONDARY
from volatility_forecasting.tables import read_table

FORECASTS = {"har": ("HAR", ACCENT), "lasso": ("Lasso", LINE), "network": ("Neural networks", SECONDARY)}
LABEL_GAP = 0.06  # smallest distance between two labels, as a share of the height of the axes


def spread_labels(heights: np.ndarray) -> np.ndarray:
    """Heights moved apart, in the same order and around the same center, until no two labels overlap."""
    order = np.argsort(heights, kind="stable")
    spread = heights[order].copy()
    for position in range(1, len(spread)):
        spread[position] = max(spread[position], spread[position - 1] + LABEL_GAP)
    result = np.empty(len(heights))
    result[order] = spread - (spread.mean() - heights.mean())
    return result


def save_gif(frames: list[Image.Image], name: str, milliseconds: int) -> None:
    """Write the frames with one palette for all of them; the last one stays longer before the start."""
    sample = Image.new("RGB", (frames[0].width, 3 * frames[0].height))
    for row, frame in enumerate((frames[0], frames[len(frames) // 2], frames[-1])):
        sample.paste(frame, (0, row * frame.height))
    palette = sample.quantize(colors=config.GIF_COLORS, method=Image.Quantize.MEDIANCUT)
    # The quantization leaves a white background slightly grey.
    palette.putpalette([255 if value > 248 else value for value in palette.getpalette()])
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    durations = [milliseconds] * (len(frames) - 1) + [config.GIF_LAST_FRAME_MILLISECONDS]
    config.ANIMATIONS_DIR.mkdir(parents=True, exist_ok=True)
    frames[0].save(config.ANIMATIONS_DIR / f"{name}.gif", save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=False)


class ForecastAnimation:
    """Each frame adds the forecasts for one more day, and what happened on the day before it."""

    def __init__(self, volatility: pd.DataFrame, title: str) -> None:
        """volatility: the measured one in the column target, and one column per model, on the forecast days."""
        self.volatility = volatility
        self.figure = Figure(figsize=(11, 6), dpi=100, facecolor="white")
        self.canvas = FigureCanvasAgg(self.figure)
        self.axis = self.figure.add_axes((0.06, 0.07, 0.76, 0.76))
        self.figure.text(0.015, 0.935, title, fontsize=19, fontweight="bold")
        self.figure.text(0.015, 0.885, "Lines: forecasts made the evening before. Dots: what happened. "
                         "Volatility per year, log scale", fontsize=12, color=TEXT_SECONDARY)
        self.day_text = self.figure.text(0.985, 0.935, "", fontsize=19, fontweight="bold", ha="right")
        self._draw_axis()
        self.dots = self.axis.plot([], [], "o", color=REFERENCE, ms=5, alpha=0.8, clip_on=False)[0]
        self.lines = {model: self.axis.plot([], [], color=color, lw=2.2)[0] for model, (_, color) in FORECASTS.items()}
        self.texts = {model: self.axis.text(0, 0, "", transform=self.axis.transAxes, va="center", fontsize=12,
                                            fontweight="bold", color=color)
                      for model, (_, color) in FORECASTS.items()}

    def _draw_axis(self) -> None:
        self.axis.set_yscale("log")
        self.axis.set_ylim(self.volatility.min().min() / 1.15, self.volatility.max().max() * 1.15)
        self.axis.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1]))
        self.axis.yaxis.set_minor_locator(NullLocator())
        self.axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        self.axis.set_xlim(self.volatility.index[0], self.volatility.index[-1])
        self.axis.xaxis.set_major_locator(MonthLocator())
        self.axis.xaxis.set_major_formatter(DateFormatter("%b"))

    def frame(self, position: int) -> Image.Image:
        """The evening before the day in the given position; one position after the last day shows everything."""
        known = self.volatility.iloc[:position]
        forecast = self.volatility.iloc[:position + 1]
        self.dots.set_data(known.index, known["target"])
        low, high = np.log(self.axis.get_ylim())
        heights = (np.log(forecast[list(FORECASTS)].iloc[-1].to_numpy()) - low) / (high - low)
        left, right = self.axis.get_xlim()
        across = (date2num(forecast.index[-1]) - left) / (right - left)
        for (model, (label, _)), height in zip(FORECASTS.items(), spread_labels(heights)):
            self.lines[model].set_data(forecast.index, forecast[model])
            self.texts[model].set(text=f"{label}  {forecast[model].iloc[-1]:.0%}", position=(across + 0.015, height))
        self.day_text.set_text(f"{forecast.index[-1]:%d %b %Y}")
        self.canvas.draw()
        return Image.fromarray(np.asarray(self.canvas.buffer_rgba())).convert("RGB")


def main(assets: dict[str, pd.DataFrame]) -> None:
    forecasts = read_table("test_forecasts", "date")
    forecasts.index = pd.to_datetime(forecasts.index)
    shown = forecasts.loc[slice(*config.TEST_FIGURE)]
    animation = ForecastAnimation(shown, "The spring of 2025, forecast one day ahead")
    save_gif([animation.frame(position) for position in range(len(shown) + 1)], "forecasts",
             config.GIF_FRAME_MILLISECONDS)

"""Description of the data: summary of each period, history of volatility and what past days say about future ones."""

import numpy as np
import pandas as pd

from volatility_forecasting import config
from volatility_forecasting.data import before_test, period
from volatility_forecasting.plotting import memory, save_figure, volatility_distribution, volatility_history
from volatility_forecasting.tables import as_text, save_csv, save_latex


def summary_table(data: pd.DataFrame) -> pd.DataFrame:
    """One row per period; volatility and VIX per year, in decimals."""
    rows = {}
    for name in config.PERIODS:
        days = period(data, name)
        rows[name] = {
            "first_day": days.index[0].date(),
            "last_day": days.index[-1].date(),
            "days": len(days),
            "median_volatility": days["volatility"].median(),
            "average_volatility": days["volatility"].mean(),
            "highest_volatility": days["volatility"].max(),
            "most_volatile_day": days["volatility"].idxmax().date(),
            "average_vix": days["vix"].mean(),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("period")


def autocorrelations(data: pd.DataFrame) -> pd.DataFrame:
    """Correlation of the return, and of the logarithm of volatility, with their own values some days earlier."""
    series = pd.DataFrame({"total_return": data["total_return"], "log_volatility": np.log(data["volatility"])})
    lags = pd.RangeIndex(1, config.AUTOCORRELATION_LAGS + 1, name="lag")
    return pd.DataFrame({name: [values.autocorr(lag) for lag in lags] for name, values in series.items()}, index=lags)


def next_day_correlations(data: pd.DataFrame) -> pd.Series:
    """Correlation of the logarithm of tomorrow's volatility with each variable known today."""
    today = pd.DataFrame({"log_volatility": np.log(data["volatility"]), "log_vix": np.log(data["vix"]),
                          "total_return": data["total_return"]})
    tomorrow = today["log_volatility"].shift(-1)
    return today.corrwith(tomorrow).rename("correlation").rename_axis("variable")


def display_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """The summary as formatted text, for the guide."""
    dates = {heading: summary[column].map(lambda day: f"{day.day} {day:%b %Y}")
             for heading, column in (("From", "first_day"), ("To", "last_day"))}
    levels = {heading: summary[column].map(lambda value: as_text(value, ".1%"))
              for heading, column in (("Median", "median_volatility"), ("Average", "average_volatility"),
                                      ("Highest", "highest_volatility"), ("Average VIX", "average_vix"))}
    table = pd.DataFrame(dates | {"Days": summary["days"].map("{:,}".format)} | levels)
    return table.rename(index=config.PERIOD_LABELS).rename_axis(None)


def main(assets: dict[str, pd.DataFrame]) -> None:
    data, known = (group[config.MARKET] for group in (assets, before_test(assets)))
    table = autocorrelations(known)
    summary = summary_table(data)
    save_csv(summary, "data_summary")
    save_latex(display_summary(summary), "data_summary")
    save_csv(next_day_correlations(known), "next_day_correlations")
    save_csv(table, "autocorrelations")
    save_figure(volatility_history(data["volatility"]), "volatility_history")
    save_figure(memory(table, len(known)), "memory")
    save_figure(volatility_distribution(known["volatility"]), "volatility_distribution")

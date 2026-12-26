"""LSTM on the validation periods: choice of its size and penalty, and accuracy next to the other models."""

from itertools import product

import pandas as pd

from volatility_forecasting import config
from volatility_forecasting.data import before_test
from volatility_forecasting.folds import validation_folds
from volatility_forecasting.neural import Settings
from volatility_forecasting.nonlinear_overview import display_grid, lowest_error, network_accuracy, network_grid
from volatility_forecasting.tables import as_text, read_table, save_csv, save_latex

LABELS = {"lasso": "Lasso", "network": "Neural network", "ensemble": "Average of ten networks", "lstm": "LSTM",
          "lstm_ensemble": "Average of ten LSTMs"}


def recurrent_settings(row: pd.Series) -> Settings:
    """The settings of a row of the grid."""
    return Settings((int(row["layers"]),), float(row["penalty"]), config.NETWORK_EPOCHS, recurrent=True)


def display_accuracy(table: pd.DataFrame) -> pd.DataFrame:
    columns = {name: name.replace("-", "--") for name in config.VALIDATION} | {"rmse": "Average"}
    shown = {heading: table[column].map(lambda value: as_text(value, ".4f")) for column, heading in columns.items()}
    return pd.DataFrame(shown).rename(index=LABELS).rename_axis(None)


def main(assets: dict[str, pd.DataFrame]) -> None:
    folds = validation_folds(before_test(assets))
    settings = [Settings((units,), penalty, config.NETWORK_EPOCHS, recurrent=True)
                for units, penalty in product(config.RECURRENT_UNITS, config.RECURRENT_PENALTIES)]
    grid, networks = network_grid(folds, settings)
    save_csv(grid.set_index("layers"), "recurrent_grid")
    save_latex(display_grid(grid), "recurrent_grid")

    results = network_accuracy(folds, networks[recurrent_settings(lowest_error(grid))])
    others = read_table("nonlinear_accuracy").query("source == 'pool'").set_index("model")
    table = pd.concat([others.loc[["lasso", "network", "ensemble"]], pd.DataFrame.from_dict(
        {"lstm": results["network"], "lstm_ensemble": results["ensemble"]}, orient="index")])
    save_csv(table.drop(columns="source").rename_axis("model"), "recurrent_accuracy")
    save_latex(display_accuracy(table), "recurrent_accuracy")

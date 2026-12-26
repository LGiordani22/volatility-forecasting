"""Main results table of the README, rewritten from the output tables."""

import pandas as pd

from volatility_forecasting import config
from volatility_forecasting.final_test import LABELS
from volatility_forecasting.tables import as_text, read_table

START, END = "<!-- results table -->\n", "<!-- end of the results table -->\n"


def p_value(value: float) -> str:
    return "< 0.001" if value < 0.001 else as_text(value, ".2f")


def stored_results() -> pd.DataFrame:
    """The errors on the test period as formatted text."""
    table = read_table("test_accuracy", "model")
    return pd.DataFrame({
        "Error": table["rmse"].map("{:.4f}".format),
        "R²": table["r_squared"].map("{:.2f}".format),
        "Average miss": table["mae_points"].map("{:.1%}".format),
        "p-value against HAR": table["p_value_har"].map(p_value),
        "p-value against the lasso": table["p_value_lasso"].map(p_value),
    }).rename(index=LABELS).rename_axis("Model")


def markdown_table(table: pd.DataFrame) -> str:
    """The table in Markdown, its index first and its numbers aligned to the right; the cells are formatted text."""
    rows = [[table.index.name, *table.columns], ["---", *["---:"] * table.shape[1]], *table.itertuples()]
    return "".join(f"| {' | '.join(row)} |\n" for row in rows)


def replace_table(text: str, table: str) -> str:
    """The text with the part between the two markers replaced by the table."""
    before, rest = text.split(START)
    _, after = rest.split(END)
    return f"{before}{START}{table}{END}{after}"


def main(assets: dict[str, pd.DataFrame]) -> None:
    text = replace_table(config.README.read_text(encoding="utf-8"), markdown_table(stored_results()))
    config.README.write_text(text, encoding="utf-8", newline="\n")

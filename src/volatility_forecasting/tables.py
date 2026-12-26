"""Output tables as CSV files and as LaTeX tabulars."""

import pandas as pd

from volatility_forecasting import config


def as_text(value: float, number_format: str) -> str:
    """Formatted number with a typographic minus sign, empty when missing."""
    return "" if pd.isna(value) else format(value, number_format).replace("-", "−")


def save_csv(table: pd.DataFrame | pd.Series, name: str, decimals: int = 6) -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.TABLES_DIR / f"{name}.csv", float_format=f"%.{decimals}f", lineterminator="\n")


def save_latex(table: pd.DataFrame, name: str) -> None:
    """Tabular with the index as first column; the cells are already formatted text."""
    rows = [" & ".join(["", *table.columns]), *(" & ".join([label, *cells]) for label, *cells in table.itertuples())]
    lines = [f"\\begin{{tabular}}{{l{'r' * table.shape[1]}}}", "\\toprule", f"{rows[0]} \\\\", "\\midrule",
             *(f"{row} \\\\" for row in rows[1:]), "\\bottomrule", "\\end{tabular}"]
    text = "\n".join(lines).replace("%", "\\%").replace("S&P", "S\\&P").replace("−", "$-$") + "\n"
    (config.TABLES_DIR / f"{name}.tex").write_text(text, encoding="utf-8", newline="\n")


def read_table(name: str, index: str | None = None) -> pd.DataFrame:
    return pd.read_csv(config.TABLES_DIR / f"{name}.csv", index_col=index)

"""Display of the results: table of the README and labels of the animation."""

import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.gifs import LABEL_GAP, spread_labels
from volatility_forecasting.readme_table import END, START, markdown_table, p_value, replace_table


def test_only_the_table_of_the_readme_changes():
    table = markdown_table(pd.DataFrame({"Error": ["0.42"]}, index=pd.Index(["HAR"], name="Model")))
    assert table == "| Model | Error |\n| --- | ---: |\n| HAR | 0.42 |\n"
    assert replace_table(f"before\n{START}old\n{END}after\n", table) == f"before\n{START}{table}{END}after\n"


def test_small_p_values_are_not_shown_as_zero():
    assert [p_value(value) for value in (0.00000002, 0.6091, np.nan)] == ["< 0.001", "0.61", ""]


def test_labels_are_moved_apart_in_the_same_order():
    spread = spread_labels(np.array([0.50, 0.10, 0.51]))
    assert list(np.argsort(spread)) == [1, 0, 2]
    assert np.diff(np.sort(spread)).min() >= LABEL_GAP - 1e-12
    assert spread.mean() == pytest.approx(0.37)

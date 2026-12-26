"""Reproduce every table and figure from the stored data snapshot, block by block and in order.

    python run_all.py                every block
    python run_all.py --only data    some blocks
"""

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from volatility_forecasting import (animation, data_overview, final_test, gifs, guide_numbers, linear_overview,
                                    nonlinear_overview, notebook, readme_table, recurrent_overview)
from volatility_forecasting.data import load_snapshot


@dataclass(frozen=True)
class Step:
    """One block of the pipeline: its entry point takes the daily data of every asset and writes the outputs."""
    name: str
    run: Callable[[dict[str, pd.DataFrame]], None]
    description: str


STEPS = (
    Step("data", data_overview.main, "summary, history and memory of volatility"),
    Step("linear", linear_overview.main, "HAR, least squares, ridge and lasso on the validation periods"),
    Step("nonlinear", nonlinear_overview.main, "boosted trees and neural networks on the validation periods"),
    Step("recurrent", recurrent_overview.main, "LSTM on the validation periods"),
    Step("animation", animation.main, "six trainings on the loss surface"),
    Step("test", final_test.main, "every model on the test period"),
    Step("gifs", gifs.main, "forecasts of the test, day by day"),
    Step("readme", readme_table.main, "main table of the README"),
    Step("notebook", notebook.main, "walk through the results"),
    Step("guide", guide_numbers.main, "numbers quoted in the guide"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=[step.name for step in STEPS], metavar="BLOCK")
    selected = parser.parse_args().only
    data = load_snapshot()
    for step in STEPS:
        if selected is None or step.name in selected:
            start = time.perf_counter()
            step.run(data)
            print(f"{step.name}: {step.description} ({time.perf_counter() - start:.1f} s)")


if __name__ == "__main__":
    main()

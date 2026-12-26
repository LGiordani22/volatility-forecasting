"""Execution of the results notebook on the stored outputs."""

import nbformat
import pandas as pd
from nbclient import NotebookClient

from volatility_forecasting import config


def main(assets: dict[str, pd.DataFrame]) -> None:
    """Run the notebook in place, without execution times so that equal outputs give equal files."""
    notebook = nbformat.read(config.NOTEBOOK, as_version=4)
    NotebookClient(notebook, kernel_name="python3", record_timing=False,
                   resources={"metadata": {"path": str(config.NOTEBOOK.parent)}}).execute()
    nbformat.write(notebook, config.NOTEBOOK)

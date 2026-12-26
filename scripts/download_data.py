"""Download prices from Yahoo Finance and the VIX from Cboe, and store the series used by the pipeline in data/.

The terms of both sources do not allow redistributing their data, so the repository does not contain them. The series
stop at config.SNAPSHOT_DATE; for newer data, change that date.
"""

from volatility_forecasting import config
from volatility_forecasting.data import (build_market, build_sectors, download_prices, download_vix, save_table,
                                         save_vix, snapshot_dir)


def main() -> None:
    directory = snapshot_dir()
    if directory.exists():
        raise SystemExit(f"{directory} already exists: delete it to download the data again")
    prices, vix = download_prices(end=config.SNAPSHOT_DATE), download_vix()
    market, sectors = build_market(prices), build_sectors(prices)
    save_table(market, "market", directory)
    save_table(sectors, "sectors", directory)
    save_vix(vix, directory)
    print(f"{directory.name}: {len(market)} days, {market.index[0].date()} to {market.index[-1].date()}")


if __name__ == "__main__":
    main()

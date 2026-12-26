"""Project parameters: paths, data sources, sample periods, models and figures."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SNAPSHOT_DATE = "2026-12-25"  # download date of the snapshot used by the pipeline

MARKET = "SPY"
# Three measures of the same market: two ETFs and the index. Each has a few wrong highs or lows, on different days.
RANGE_TICKERS = {"SPY": "range_spy", "IVV": "range_ivv", "^GSPC": "range_index"}
SECTORS = ("XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY")
MINIMUM_ASSET_DAYS = 252  # days of history before a sector is used to train a model
FIRST_DAY = "2000-06-01"  # first full month of IVV
VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
HTTP_TIMEOUT_SECONDS = 60

TRADING_DAYS_PER_YEAR = 252
NOISE_SIMULATION = {"days": 20_000, "steps": 2_000, "seed": 20261225}

# Every choice is made on three validation periods, each forecast by models trained on all the days before it.
# The test period is used once, at the end.
VALIDATION = {"2010-2013": ("2010-01-01", "2013-12-31"), "2014-2017": ("2014-01-01", "2017-12-31"),
              "2018-2021": ("2018-01-01", "2021-12-31")}
TEST = ("2022-01-01", "2026-11-30")
PERIOD_LABELS = {"2000-2009": "Learning only", "2010-2013": "Validation, first", "2014-2017": "Validation, second",
                 "2018-2021": "Validation, third", "2022-2026": "Test"}
PERIODS = {"2000-2009": (FIRST_DAY, "2009-12-31"), **VALIDATION, "2022-2026": TEST}

LAGS = 22  # past days seen one by one, about one month
VOLATILITY_AVERAGES = (5, 22, 66, 132)  # days, up to half a year
VIX_AVERAGES = (66, 132)
RETURN_SUMS = (5, 22)

# Penalties tried on the validation periods, from almost none to one that leaves only the average.
RIDGE_PENALTIES = tuple(10 ** (exponent / 4) for exponent in range(-4, 25))
LASSO_PENALTIES = tuple(10 ** (exponent / 10) for exponent in range(-40, 0))
STABILITY_WINDOW_YEARS = 8
STRONG_LASSO_PENALTY = LASSO_PENALTIES[23]  # about 0.02, stronger than the chosen one, to see which variables survive
TRAINING_SIZES = (250, 500, 1000, 2000)  # most recent days before the last validation period, besides all of them

# Boosted trees: sizes tried on the validation periods; the number of trees is chosen on them too.
BOOSTING_LEAVES = (2, 4, 8, 16)
BOOSTING_RATE = 0.05
BOOSTING_MAX_TREES = 5000
BOOSTING_LEAF_DAYS = 20  # smallest number of days in a leaf

# Neural networks: every combination of layers and penalty is trained with every seed on every validation period.
SEEDS = tuple(range(10))
NETWORK_LAYERS = ((32, 32), (64, 32))
NETWORK_PENALTIES = (0.0001, 0.001, 0.01, 0.1)
# A strong penalty can switch the hidden layers off and leave a linear model: such a network is reported, not chosen.
SMALLEST_HIDDEN_SHARE = 0.05
NETWORK_EPOCHS = 15
LEARNING_RATE = 0.001
BATCH_DAYS = 64
WORKERS = 10  # networks trained at the same time
# Networks trained on the S&P 500 alone see ten times fewer days, and need more epochs.
FIRST_NETWORK = {"hidden": (32, 32), "penalty": 0.01, "epochs": 25, "direct": False, "decreasing": False}
MARKET_NETWORK = {"hidden": (32, 32), "penalty": 0.01, "epochs": 40}
# LSTM: every combination of units and penalty, trained like the networks above on the same days.
RECURRENT_UNITS = (16, 32)
RECURRENT_PENALTIES = (0.0001, 0.001, 0.01)
ILLUSTRATED_RATES = (0.00001, 0.001, 0.1)
ILLUSTRATED_EPOCHS = 60
UNRESTRAINED_EPOCHS = 200

LANDSCAPE_SEEDS = tuple(range(6))
LANDSCAPE_POINTS = 61  # per side of the grid
LANDSCAPE_MARGIN = 0.35  # of the space covered by the trainings, on every side
GIF_COLORS = 128
GIF_FRAME_MILLISECONDS = 130
GIF_LAST_FRAME_MILLISECONDS = 4000
RECORDED_POINTS = 320  # of every training shown in the animation, denser at the start

OUTPUT_DIR = ROOT / "outputs"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
ANIMATIONS_DIR = OUTPUT_DIR / "animations"
GUIDE_NUMBERS = ROOT / "guide" / "numbers.tex"
README = ROOT / "README.md"
NOTEBOOK = ROOT / "notebooks" / "results.ipynb"

AUTOCORRELATION_LAGS = 60
MONTH_DAYS = 22  # trading days in a month
EXAMPLE_DAY = "2009-02-05"  # day followed by hand in the guide: the high or low of SPY is wrong
FORECAST_EXAMPLE_DAY = "2020-03-05"  # evening in which the forecast followed by hand is made
FORECAST_FIGURE = ("2020-01-02", "2020-06-30")
TEST_FIGURE = ("2025-02-03", "2025-06-30")

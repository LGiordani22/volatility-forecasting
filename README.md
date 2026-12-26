# Can a neural network predict how much the market will move?

Nobody knows whether the S&P 500 will rise or fall tomorrow. **How much** it will move is another matter: calm days
follow calm days, and wild days follow wild ones. This project forecasts the volatility of the next day with linear
models, boosted trees and neural networks, all with the same information, and asks whether the flexibility of a network
is worth its price. The data go from June 2000 to November 2026.

![Six trainings of the same neural network](outputs/animations/trainings.webp)

*Six real trainings of the same network, from different random weights. Left: the way down the surface of the error.
Right: the forecasts for the first half of 2020, while they improve.*

## The answer

**Yes, but not better than a good regression.** The last five years, 1,232 days from January 2022, were kept aside and
used only once, when every choice had been made:

<!-- results table -->
| Model | Error | R² | Average miss | p-value against HAR | p-value against the lasso |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same as today | 0.5097 | 0.14 | 4.6% | < 0.001 | < 0.001 |
| HAR | 0.4177 | 0.42 | 3.7% |  | < 0.001 |
| Lasso | 0.3858 | 0.51 | 3.4% | < 0.001 |  |
| Boosted trees | 0.3870 | 0.51 | 3.4% | < 0.001 | 0.43 |
| Average of ten networks | 0.3865 | 0.51 | 3.4% | < 0.001 | 0.61 |
| Average of ten LSTMs | 0.3856 | 0.51 | 3.4% | < 0.001 | 0.75 |
<!-- end of the results table -->

*Error: root mean squared error of the logarithm of volatility. R²: share of the squared error of a constant forecast
that the model removes. Average miss: in points of volatility per year. p-values: Diebold–Mariano test with Newey–West
standard errors; a small one means that the difference is hard to explain by chance.*

Is an error of 0.39 large? It means that a forecast is typically wrong by a factor of about 1.5: with a forecast of 10%,
the volatility measured the next day is often between 7% and 15%. But no model could reach zero, because the volatility
of a day is not observed: it is measured, with noise, from the highest and the lowest price. In a simulation where the true
volatility never changes, that noise alone gives an error of about 0.29.

- **Information matters more than method.** HAR, the usual benchmark, looks only at past volatility. Adding the VIX, the
  returns and the calendar cuts the error by 7–8% over the whole test, and every method does better than HAR in every
  year.
- **Among the models that use them there is no winner.** Lasso, trees, networks and LSTMs differ in the third decimal, and
  none of the differences can be told from luck.
- **The relation is almost a straight line.** On the scale of logarithms there is little to bend, so the ability to bend
  is worth little. On the validation days the networks did best when a strong penalty made them nearly linear.

![Squared error saved with respect to HAR](outputs/figures/test_gains.png)

## One storm, day by day

![Forecasts of the spring of 2025](outputs/animations/forecasts.gif)

The first jump of April 2025 took every model by surprise. From the next day the lasso and the networks rise together,
sooner and higher than HAR. The line of the neural networks is the average forecast of ten of them: each starts from
different random weights and makes slightly different errors, which partly cancel out.

## Method

| | |
| --- | --- |
| **Target** | Volatility of the next day, in logarithms, from the high–low range (Parkinson, 1980); every day the median of the ranges of SPY, IVV and the index, so that a single wrong price does no harm |
| **Variables** | 103, the same for every model except HAR: 22 past days of volatility, VIX, return and fall, longer averages, calendar |
| **Linear models** | HAR (Corsi, 2009), least squares, ridge, lasso |
| **Trees** | Gradient boosting |
| **Networks** | Two hidden layers of 32 neurons with a direct link from the variables to the forecast; an LSTM that reads the days in order |
| **More examples** | Lasso, trees and networks learn from the eleven sector ETFs too, and are judged on the S&P 500 alone |
| **Choices** | Made on three periods, 2010–2013, 2014–2017 and 2018–2021, each forecast by models that saw only the days before it |
| **Test** | 2022 to November 2026, used once; the models learn from the days up to 2021 and are never updated |

One thing must be declared: in the first trials with the data HAR, with and without the VIX, had already been computed on
2023–2026. None of the other models had seen those days, and no choice was made on them.

The [guide](guide/guide.pdf) explains every step from the beginning, for readers who know neither finance nor neural
networks: what volatility and the VIX are, one forecast by hand, how a network learns, and what the results cannot say.
The [notebook](notebooks/results.ipynb) walks through the results. The animation at the top is also a
[page](outputs/animations/trainings.html) that can be turned with the mouse: download it and open it in a browser.

## Reproduce

Python 3.12 or later. From the root of the repository:

```
python -m venv .venv
.venv\Scripts\activate            # source .venv/bin/activate on macOS and Linux
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py
python run_all.py
pytest
```

The terms of Yahoo and Cboe do not allow redistributing their data, so the repository does not contain them:
`download_data.py` takes them from the two sites, up to the date written in `src/volatility_forecasting/config.py`. Yahoo
sometimes corrects past prices, so the numbers may differ slightly from those stored in `outputs/`.

`run_all.py` rebuilds every table and figure; training hundreds of networks takes about half an hour on a desktop with six
cores. `python run_all.py --only linear` runs a single block. `python scripts/record_trainings.py` records the animation
at the top, and needs Chrome or Edge. The guide is compiled with `latexmk -pdf guide.tex` in `guide/`.

`requirements.txt` pins the packages used directly, `requirements-lock.txt` all of them. The stored outputs were produced
on Windows with Python 3.14; on other systems the last decimals of the networks and the font of the figures may differ.

## Contents

```
src/         the volatility_forecasting package
tests/       tests of the data, variables, periods, models and measures
outputs/     tables (CSV and LaTeX), figures (PDF and PNG) and animations
notebooks/   walk through the results
guide/       the guide, in LaTeX and PDF
scripts/     download of the data and recording of the animation
run_all.py   the whole pipeline
```

## Data

Prices come from Yahoo Finance and the [VIX](https://www.cboe.com/tradable_products/vix/vix_historical_data/) from Cboe.
The repository contains neither, only the results computed from them, for research and teaching. Nothing here is investment
advice.

## References

The main ones; the complete list is in the guide.

- Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. *Journal of Financial Econometrics*.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing Predictive Accuracy. *Journal of Business and Economic Statistics*.
- Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*.
- Li, H., Xu, Z., Taylor, G., Studer, C. and Goldstein, T. (2018). Visualizing the Loss Landscape of Neural Nets.
  *Advances in Neural Information Processing Systems*.
- Parkinson, M. (1980). The Extreme Value Method for Estimating the Variance of the Rate of Return. *Journal of Business*.
- Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso. *Journal of the Royal Statistical Society,
  Series B*.

## License

The code is released under the [MIT license](LICENSE). The data belong to their sources.

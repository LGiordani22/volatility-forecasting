"""Linear models on simulated data, and separation of the test period."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso, LinearRegression, Ridge

from volatility_forecasting.evaluation import accuracy, diebold_mariano
from volatility_forecasting.features import Sample
from volatility_forecasting.linear import coefficients, fit, penalty_path, predict, unit_coefficients


@pytest.fixture
def samples():
    generator = np.random.default_rng(0)
    inputs = pd.DataFrame(generator.normal(3, [1, 5, 2], (400, 3)), columns=["a", "b", "c"])
    target = 1 + 0.8 * inputs["a"] - 0.2 * inputs["b"] + pd.Series(generator.normal(0, 0.1, 400))
    return Sample(inputs[:300], target[:300]), Sample(inputs[300:], target[300:])


def test_least_squares_recovers_the_true_coefficients(samples):
    intercept, slopes = unit_coefficients(fit(samples[0], LinearRegression()), samples[0].inputs.columns)
    assert intercept == pytest.approx(1, abs=0.1)
    assert slopes.to_numpy() == pytest.approx([0.8, -0.2, 0], abs=0.02)


def test_unit_coefficients_reproduce_the_forecast(samples):
    model = fit(samples[0], Ridge(50))
    intercept, slopes = unit_coefficients(model, samples[0].inputs.columns)
    by_hand = intercept + samples[1].inputs @ slopes
    assert predict(model, samples[1].inputs).to_numpy() == pytest.approx(by_hand.to_numpy())


def test_lasso_drops_the_useless_variable_and_ridge_does_not(samples):
    names = samples[0].inputs.columns
    assert list(coefficients(fit(samples[0], Lasso(0.05)), names) != 0) == [True, True, False]
    assert (coefficients(fit(samples[0], Ridge(50)), names) != 0).all()


def test_standardization_uses_the_estimation_sample_only(samples):
    training, validation = samples
    model = fit(training, Ridge(1))
    predict(model, validation.inputs * 100)
    assert model[0].mean_ == pytest.approx(training.inputs.mean().to_numpy())


@pytest.mark.parametrize("name", ["ridge", "lasso"])
def test_coefficients_shrink_as_the_penalty_grows(samples, name):
    errors, path = penalty_path(name, *samples)
    assert path.abs().sum(axis=1).is_monotonic_decreasing
    assert errors["training_rmse"].is_monotonic_increasing


def test_accuracy_of_a_perfect_and_of_a_constant_forecast():
    target = pd.Series([-2.0, -1.0, -3.0])
    assert accuracy(target, target, -2.0) == {"rmse": 0, "mae_points": 0, "r_squared": 1}
    assert accuracy(target, pd.Series(-2.0, index=target.index), -2.0)["r_squared"] == 0


def test_equal_accuracy_is_rejected_only_when_one_forecast_is_better():
    generator = np.random.default_rng(0)
    target, first, second = (pd.Series(generator.normal(size=2000)) for _ in range(3))
    same = diebold_mariano(target, target + first, target + second)
    better = diebold_mariano(target, target + 0.8 * first, target + second)
    assert same["p_value"] > 0.05
    assert better["statistic"] < -5 and better["p_value"] < 0.001


def test_equal_accuracy_is_rejected_as_often_as_it_should_when_errors_are_correlated():
    generator = np.random.default_rng(1)
    rejected = []
    for _ in range(400):
        noise = generator.normal(size=(2, 1000))
        first, second = (pd.Series(1 + 0.5 * row[1:] + 0.5 * row[:-1]) for row in noise)
        rejected.append(diebold_mariano(pd.Series(0.0, index=first.index), first, second)["p_value"] < 0.05)
    assert np.mean(rejected) == pytest.approx(0.05, abs=0.03)

"""Training of the networks, order of their neurons, and boosted trees."""

import numpy as np
import pandas as pd
import pytest
import torch

from volatility_forecasting.boosting import fit_trees
from volatility_forecasting.features import LAGS, Sample
from volatility_forecasting.landscape import matched_paths, network_with, plane_through, renumber, unpack
from volatility_forecasting.neural import DaysInOrder, Settings, flat_weights, hidden_share, train

SETTINGS = Settings((8, 6), 0.0, epochs=30, learning_rate=0.01)


@pytest.fixture(scope="module")
def sample():
    generator = np.random.default_rng(0)
    inputs = pd.DataFrame(generator.normal(2, 3, (1500, 2)), columns=["a", "b"])
    return Sample(inputs, np.abs(inputs["a"] - 2) + 0.2 * inputs["b"] + generator.normal(0, 0.1, 1500))


def error(forecast, sample):
    return float(np.sqrt(((sample.target - forecast) ** 2).mean()))


def test_network_learns_a_relation_that_is_not_linear(sample):
    run = train(sample, SETTINGS, seed=0)
    linear = np.polynomial.polynomial.polyfit(sample.inputs["a"], sample.target, 1)
    assert error(run.predict(sample.inputs), sample) < 0.3
    assert error(linear[0] + linear[1] * sample.inputs["a"], sample) > 1
    assert hidden_share(run, sample.inputs) > 0.5


def test_strong_penalty_switches_the_hidden_layers_off(sample):
    linear = Sample(sample.inputs, sample.inputs["a"] + sample.inputs["b"])
    assert hidden_share(train(linear, Settings((8, 6), 0.1, epochs=40, learning_rate=0.01), seed=0), sample.inputs) < 0.01


def test_same_seed_gives_the_same_network_and_another_seed_does_not(sample):
    first, again, other = (train(sample, Settings((4,), 0.0, epochs=2), seed).predict(sample.inputs) for seed in (0, 0, 1))
    assert first.equals(again) and not first.equals(other)


def test_watched_days_do_not_change_the_training(sample):
    strange = Sample(sample.inputs * 10, sample.target * -5)
    alone, watched = (train(sample, Settings((4,), 0.0, epochs=2), 0, others).predict(sample.inputs)
                      for others in (None, {"validation": strange}))
    assert alone.equals(watched)


def test_renumbered_neurons_give_the_same_forecasts(sample):
    run = train(sample, SETTINGS, seed=0)
    generator = np.random.default_rng(1)
    order = [(generator.permutation(size), generator.choice([-1.0, 1.0], size)) for size in SETTINGS.hidden]
    parts = renumber(unpack(flat_weights(run.network), run.network), order)
    renumbered = network_with(np.concatenate([part.ravel() for part in parts]), 2, SETTINGS)
    inputs = run.scaler.inputs(sample.inputs)
    assert renumbered(inputs).detach().numpy() == pytest.approx(run.network(inputs).detach().numpy(), abs=1e-4)


def test_matching_recognizes_a_network_with_its_neurons_in_another_order(sample):
    run, copy = (train(sample, SETTINGS, seed=0, record=True) for _ in range(2))
    order = [(np.arange(size)[::-1], np.ones(size)) for size in SETTINGS.hidden]
    copy.path[:] = [np.concatenate([part.ravel() for part in renumber(unpack(row, run.network), order)])
                    for row in copy.path]
    first, second = matched_paths([run, copy], SETTINGS)
    assert second[-1] == pytest.approx(first[-1], abs=1e-5)


def test_plane_has_perpendicular_directions_of_length_one():
    paths = [np.random.default_rng(seed).normal(size=(3, 20)) for seed in range(4)]
    plane = plane_through(paths)
    assert plane.axes @ plane.axes.T == pytest.approx(np.eye(2), abs=1e-10)
    assert plane.coordinates(plane.weights(np.array([[1.0, -2.0]]))) == pytest.approx(np.array([[1.0, -2.0]]))


def test_boosted_trees_learn_a_relation_that_is_not_linear(sample):
    assert error(fit_trees(sample, leaves=4, trees=300).predict(sample.inputs), sample) < 0.3


def test_lstm_reads_the_days_from_the_oldest_to_the_last():
    names = [*LAGS, "monday"]
    days = DaysInOrder.sequence(torch.arange(len(names), dtype=torch.float32).unsqueeze(0))[0]
    read = [[names[int(position)] for position in day] for day in days]
    assert read[0] == ["volatility_21", "vix_21", "return_21", "fall_21", "monday"]
    assert read[-1] == ["volatility_0", "vix_0", "return_0", "fall_0", "monday"]


def test_lstm_learns_a_relation_that_depends_on_the_order_of_the_days():
    inputs = pd.DataFrame(np.random.default_rng(0).normal(size=(2000, len(LAGS))), columns=LAGS)
    sample = Sample(inputs, (inputs["return_0"] * inputs["return_1"]).rename("target"))
    run = train(sample, Settings((8,), 0.0, epochs=25, learning_rate=0.01, recurrent=True), seed=0)
    assert error(run.predict(inputs), sample) < 0.5 * sample.target.std()

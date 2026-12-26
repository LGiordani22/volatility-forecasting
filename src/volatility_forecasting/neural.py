"""Neural networks, with ordinary layers or with an LSTM: definition, training and forecasts."""

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from volatility_forecasting import config
from volatility_forecasting.features import LAGS, SERIES, Sample

torch.set_num_threads(1)  # small networks do not gain from several threads, and the results stay reproducible

_samples: dict[str, tuple[Sample, dict[str, Sample]]] = {}  # in every worker process, filled when it starts


@dataclass(frozen=True)
class Settings:
    """Choices made before the training.

    hidden:     neurons of each hidden layer, or units of the LSTM
    penalty:    on the squared weights, as in ridge
    direct:     whether the inputs also reach the output through a linear model, without crossing the hidden layers
    decreasing: whether the learning rate falls to zero, along half a cosine, during the training
    recurrent:  whether an LSTM that reads the days in order takes the place of the hidden layers
    """
    hidden: tuple[int, ...]
    penalty: float
    epochs: int
    learning_rate: float = config.LEARNING_RATE
    direct: bool = True
    decreasing: bool = True
    recurrent: bool = False


class DaysInOrder(nn.Module):
    """LSTM that reads the lags one day at a time, from the oldest to the last, and returns its state at the end.

    The inputs start with features.LAGS; the other variables have no date and are shown again with every day.
    """
    def __init__(self, inputs: int, units: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(len(SERIES) + inputs - len(LAGS), units, batch_first=True)

    @staticmethod
    def sequence(inputs: torch.Tensor) -> torch.Tensor:
        """observations x days x variables"""
        days = inputs[:, :len(LAGS)].unflatten(1, (len(SERIES), config.LAGS)).flip(2).transpose(1, 2)
        others = inputs[:, len(LAGS):].unsqueeze(1).expand(-1, config.LAGS, -1)
        return torch.cat([days, others], dim=2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.lstm(self.sequence(inputs))[0][:, -1]


class Network(nn.Module):
    def __init__(self, inputs: int, settings: Settings) -> None:
        super().__init__()
        layers, width = [], inputs
        for neurons in settings.hidden:
            layers += [DaysInOrder(width, neurons)] if settings.recurrent else [nn.Linear(width, neurons), nn.Tanh()]
            width = neurons
        self.layers = nn.Sequential(*layers, nn.Linear(width, 1))
        self.direct = nn.Linear(inputs, 1, bias=False) if settings.direct else None
        if settings.direct:  # at the start the hidden layers add nothing to the linear part
            nn.init.zeros_(self.layers[-1].weight)
            nn.init.zeros_(self.layers[-1].bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.layers(inputs)
        return (output if self.direct is None else output + self.direct(inputs)).squeeze(1)


@dataclass(frozen=True)
class Scaler:
    """Mean and standard deviation of the inputs and of the target on the training sample."""
    input_mean: np.ndarray
    input_scale: np.ndarray
    target_mean: float
    target_scale: float

    @classmethod
    def of(cls, sample: Sample) -> "Scaler":
        inputs, target = sample.inputs.to_numpy(), sample.target.to_numpy()
        return cls(inputs.mean(axis=0), inputs.std(axis=0), float(target.mean()), float(target.std()))

    def inputs(self, inputs: pd.DataFrame) -> torch.Tensor:
        return torch.tensor((inputs.to_numpy() - self.input_mean) / self.input_scale, dtype=torch.float32)

    def target(self, target: pd.Series) -> torch.Tensor:
        return torch.tensor((target.to_numpy() - self.target_mean) / self.target_scale, dtype=torch.float32)


@dataclass(frozen=True)
class Training:
    """A trained network.

    history: RMSE on each of the watched samples after every epoch, from 0 (random weights)
    path:    all the weights, from the random ones to the last, one row for each of the recorded steps, if asked for
    """
    network: Network
    scaler: Scaler
    history: pd.DataFrame
    path: np.ndarray | None = None

    def predict(self, inputs: pd.DataFrame) -> pd.Series:
        with torch.no_grad():
            output = self.network(self.scaler.inputs(inputs)).numpy()
        return pd.Series(output * self.scaler.target_scale + self.scaler.target_mean, index=inputs.index)


def hidden_share(run: Training, inputs: pd.DataFrame) -> float:
    """Standard deviation of what the hidden layers add to the forecast, relative to that of the whole forecast."""
    scaled = run.scaler.inputs(inputs)
    with torch.no_grad():
        return float(run.network.layers(scaled).std() / run.network(scaled).std())


def flat_weights(network: Network) -> np.ndarray:
    return torch.cat([values.detach().flatten() for values in network.parameters()]).numpy().copy()


def recorded_steps(steps: int) -> np.ndarray:
    """The steps to record, closer to each other at the start, when the network changes the most."""
    return np.unique(np.round(np.linspace(0, 1, config.RECORDED_POINTS) ** 3 * steps).astype(int))


def train(sample: Sample, settings: Settings, seed: int, watched: dict[str, Sample] | None = None,
          record: bool = False) -> Training:
    """Adam on small batches for a fixed number of epochs. The watched samples are measured, never used to learn."""
    torch.manual_seed(seed)
    scaler = Scaler.of(sample)
    inputs, target = scaler.inputs(sample.inputs), scaler.target(sample.target)
    network = Network(inputs.shape[1], settings)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate, weight_decay=settings.penalty)
    steps = settings.epochs * -(-len(target) // config.BATCH_DAYS)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps) if settings.decreasing else None
    held = {name: (scaler.inputs(other.inputs), scaler.target(other.target)) for name, other in (watched or {}).items()}

    def errors() -> dict[str, float]:
        with torch.no_grad():
            return {name: scaler.target_scale * float(((network(x) - y) ** 2).mean().sqrt())
                    for name, (x, y) in held.items()}

    history, path, step = [errors()], [flat_weights(network)], 0
    recorded = set(recorded_steps(steps).tolist()) if record else set()
    for _ in range(settings.epochs):
        for batch in torch.randperm(len(target)).split(config.BATCH_DAYS):
            optimizer.zero_grad()
            ((network(inputs[batch]) - target[batch]) ** 2).mean().backward()
            optimizer.step()
            if schedule is not None:
                schedule.step()
            step += 1
            if step in recorded:
                path.append(flat_weights(network))
        history.append(errors())
    return Training(network, scaler, pd.DataFrame(history).rename_axis("epoch"), np.array(path) if record else None)


def train_all(samples: dict[str, tuple[Sample, dict[str, Sample]]],
              jobs: Iterable[tuple[str, Settings, int]]) -> list[Training]:
    """One network for every job, several at a time. A job is the name of a sample, the settings and the seed;
    each sample comes with those to watch."""
    with ProcessPoolExecutor(config.WORKERS, initializer=_receive, initargs=(samples,)) as pool:
        return list(pool.map(_train_job, jobs))


def _receive(samples: dict[str, tuple[Sample, dict[str, Sample]]]) -> None:
    _samples.update(samples)


def _train_job(job: tuple[str, Settings, int]) -> Training:
    name, settings, seed = job
    sample, watched = _samples[name]
    return train(sample, settings, seed, watched)

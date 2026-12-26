"""Loss surface of the network on a plane that follows several trainings from different starting weights."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from volatility_forecasting import config
from volatility_forecasting.features import Sample
from volatility_forecasting.neural import Network, Settings, Training

Order = list[tuple[np.ndarray, np.ndarray]]  # for each hidden layer, the new order of its neurons and their signs
MATCHING_ROUNDS = 30


@dataclass(frozen=True)
class Plane:
    """Plane in the space of the weights: a point and two perpendicular directions of length one."""
    origin: np.ndarray
    axes: np.ndarray

    def coordinates(self, weights: np.ndarray) -> np.ndarray:
        return (weights - self.origin) @ self.axes.T

    def weights(self, coordinates: np.ndarray) -> np.ndarray:
        return self.origin + coordinates @ self.axes


@dataclass(frozen=True)
class Landscape:
    """x, y: positions on the plane; surface: loss, y by x; paths: positions of each training; heights: loss there."""
    plane: Plane
    x: np.ndarray
    y: np.ndarray
    surface: np.ndarray
    paths: list[np.ndarray]
    heights: list[np.ndarray]


def unpack(weights: np.ndarray, network: Network) -> list[np.ndarray]:
    """The weights and the constants of each layer, from the first to the output, then those of the direct link."""
    shapes = [tuple(values.shape) for values in network.parameters()]
    ends = np.cumsum([np.prod(shape) for shape in shapes])
    return [part.reshape(shape) for part, shape in zip(np.split(weights, ends[:-1]), shapes)]


def renumber(parts: list[np.ndarray], order: Order) -> list[np.ndarray]:
    """The same network with its neurons in another order, some with the sign changed on both sides.

    The hyperbolic tangent is odd, so a neuron with all its weights reversed gives the same forecasts.
    """
    parts = list(parts)
    for layer, (neurons, signs) in enumerate(order):
        parts[2 * layer] = parts[2 * layer][neurons] * signs[:, None]
        parts[2 * layer + 1] = parts[2 * layer + 1][neurons] * signs
        parts[2 * layer + 2] = parts[2 * layer + 2][:, neurons] * signs
    return parts


def matching_order(reference: list[np.ndarray], other: list[np.ndarray], layers: int) -> Order:
    """The order that brings the weights of a network closest to those of another, one layer at a time.

    The first round looks only at what enters each neuron, because the following layer is not in order yet.
    """
    order = [(np.arange(len(other[2 * layer])), np.ones(len(other[2 * layer]))) for layer in range(layers)]
    for number in range(MATCHING_ROUNDS):
        for layer in range(layers):
            order[layer] = (np.arange(len(other[2 * layer])), np.ones(len(other[2 * layer])))
            current = renumber(other, order)
            similarity = (reference[2 * layer] @ current[2 * layer].T
                          + np.outer(reference[2 * layer + 1], current[2 * layer + 1]))
            if number > 0:
                similarity += reference[2 * layer + 2].T @ current[2 * layer + 2]
            rows, neurons = linear_sum_assignment(-np.abs(similarity))
            order[layer] = (neurons, np.where(similarity[rows, neurons] < 0, -1.0, 1.0))
    return order


def matched_paths(runs: list[Training], settings: Settings) -> list[np.ndarray]:
    """The paths of the trainings, with the neurons of each network numbered like those of the first."""
    network, layers = runs[0].network, len(settings.hidden)
    reference = unpack(runs[0].path[-1], network)
    paths = [runs[0].path]
    for run in runs[1:]:
        order = matching_order(reference, unpack(run.path[-1], network), layers)
        paths.append(np.array([np.concatenate([part.ravel() for part in renumber(unpack(row, network), order)])
                               for row in run.path], dtype=np.float32))
    return paths


def plane_through(paths: list[np.ndarray]) -> Plane:
    """The plane through the average final point: one direction goes back to the average start, the other is the one
    along which the trainings differ the most."""
    starts, ends = (np.array([path[position] for path in paths]) for position in (0, -1))
    origin = ends.mean(axis=0)
    back = starts.mean(axis=0) - origin
    back /= np.linalg.norm(back)
    differences = np.vstack([starts - starts.mean(axis=0), ends - origin])
    differences -= np.outer(differences @ back, back)
    across = np.linalg.svd(differences, full_matrices=False)[2][0]
    return Plane(origin, np.stack([across, back]))


def network_with(weights: np.ndarray, inputs: int, settings: Settings) -> Network:
    network = Network(inputs, settings)
    torch.nn.utils.vector_to_parameters(torch.tensor(weights, dtype=torch.float32), network.parameters())
    return network


def losses(weights: np.ndarray, settings: Settings, inputs: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """Mean squared error, on the standardized target, of the network with each row of weights."""
    with torch.no_grad():
        return np.array([float(((network_with(row, inputs.shape[1], settings)(inputs) - target) ** 2).mean())
                         for row in weights])


def loss_landscape(runs: list[Training], paths: list[np.ndarray], settings: Settings, sample: Sample) -> Landscape:
    """The surface over a grid that contains all the paths with a margin around them."""
    plane = plane_through(paths)
    positions = [plane.coordinates(path) for path in paths]
    points = np.vstack(positions)
    low, high = points.min(axis=0), points.max(axis=0)
    margin = config.LANDSCAPE_MARGIN * (high - low)
    x, y = np.linspace(low - margin, high + margin, config.LANDSCAPE_POINTS).T
    grid = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    scaler = runs[0].scaler
    data = scaler.inputs(sample.inputs), scaler.target(sample.target)
    return Landscape(plane, x, y, losses(plane.weights(grid), settings, *data).reshape(len(y), len(x)), positions,
                     [losses(plane.weights(path), settings, *data) for path in positions])


def share_on_plane(plane: Plane, path: np.ndarray) -> float:
    """Share of the squared distance between the first and the last weights that lies on the plane."""
    move = path[-1] - path[0]
    return float(((plane.axes @ move) ** 2).sum() / (move @ move))

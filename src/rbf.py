from __future__ import annotations

import numpy as np


def build_centers() -> np.ndarray:
    x_coords = np.linspace(-4.0, 4.0, 5)
    y_coords = np.linspace(-4.0, 4.0, 3)
    mesh_x, mesh_y = np.meshgrid(x_coords, y_coords)
    return np.column_stack((mesh_x.ravel(), mesh_y.ravel()))


def evaluate_basis(points: np.ndarray, centers: np.ndarray, width: float) -> np.ndarray:
    deltas = points[:, None, :] - centers[None, :, :]
    squared_norm = np.sum(deltas**2, axis=2)
    return np.exp(-squared_norm / (2.0 * width**2))

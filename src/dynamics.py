from __future__ import annotations

import numpy as np


def leader_reference(t: float) -> tuple[float, float, float]:
    y = 0.5 * np.sin(t) + 0.3 * np.cos(0.5 * t)
    y_dot = 0.5 * np.cos(t) - 0.15 * np.sin(0.5 * t)
    y_ddot = -0.5 * np.sin(t) - 0.075 * np.cos(0.5 * t)
    return float(y), float(y_dot), float(y_ddot)


def follower_nonlinearities(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x1 = x[:, 0]
    x2 = x[:, 1]

    f1 = 1.0 + 0.3 * np.cos(x1) ** 2
    f2 = 1.2 + 0.1 * np.sin(x1 * x2)
    g1 = 0.4 * x1 * np.sin(x2**2)
    g2 = x1 * x2 + 0.2 * np.cos(x1)
    return f1, f2, g1, g2

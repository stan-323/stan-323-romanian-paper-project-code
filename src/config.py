from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SimulationConfig:
    dt: float = 0.002
    horizon: float = 30.0
    seed: int = 7
    num_agents: int = 5
    init_low: float = -0.5
    init_high: float = 0.5
    tau: float = 0.02
    ell: float = 1.0
    k1: float = 10.0
    k2: float = 10.0
    p1: float = 2.0
    p2: float = 2.0
    f0: float = 1.0
    gamma: float = 3.0
    c: float = 0.2
    rho0: float = 0.1
    basis_width: float = 2.0
    control_limit: float = 60.0
    results_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[1] / "results"
    )
    initial_states: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                [0.24, -0.46],
                [-0.20, 0.35],
                [0.08, -0.18],
                [0.16, 0.28],
                [0.31, -0.32],
            ],
            dtype=float,
        )
    )
    adjacency: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 1.0],
                [1.5, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.2, 0.0, 0.0, 0.8],
                [0.0, 0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.5, 0.0],
            ],
            dtype=float,
        )
    )
    pinning: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    )

    @property
    def steps(self) -> int:
        return int(self.horizon / self.dt)

    @property
    def degrees(self) -> np.ndarray:
        return self.adjacency.sum(axis=1)


def make_config() -> SimulationConfig:
    return SimulationConfig()

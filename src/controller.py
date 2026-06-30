from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimulationConfig
from .dynamics import follower_nonlinearities, leader_reference
from .rbf import evaluate_basis


@dataclass
class TheoryControllerSnapshot:
    leader_output: float
    outputs: np.ndarray
    tracking_error: np.ndarray
    z1: np.ndarray
    z2: np.ndarray
    alpha: np.ndarray
    v_dot: np.ndarray
    xi_dot: np.ndarray
    filtered_command: np.ndarray
    compensation: np.ndarray
    filter_error: np.ndarray
    control: np.ndarray
    rho_hat: np.ndarray
    rho_hat_dot: np.ndarray
    s1_basis_norm_sq: np.ndarray
    s2_basis_norm_sq: np.ndarray


def compute_theory_controller_step(
    t: float,
    x: np.ndarray,
    v: np.ndarray,
    xi: np.ndarray,
    rho_hat: np.ndarray,
    config: SimulationConfig,
    centers: np.ndarray,
) -> TheoryControllerSnapshot:
    leader_y, leader_y_dot, _ = leader_reference(t)
    f1, f2, g1, g2 = follower_nonlinearities(x)
    outputs = x[:, 0]
    velocities = x[:, 1]
    basis_values = evaluate_basis(x, centers, config.basis_width)
    basis_norm_sq = np.sum(basis_values**2, axis=1)
    denominator = config.degrees + config.pinning

    z1 = (
        (config.degrees + config.pinning) * outputs
        - config.adjacency @ outputs
        - config.pinning * leader_y
    )
    tracking_error = outputs - leader_y

    bg1_exact = (
        denominator * g1
        - config.adjacency @ (f1 * velocities + g1)
        - config.pinning * leader_y_dot
    )

    alpha = (
        -config.k1 * z1
        -0.5 * z1
        -0.5 * rho_hat * z1 * basis_norm_sq / (config.p1**2)
        - bg1_exact
    ) / (denominator * f1)

    filter_error = v - alpha
    v_dot = (-v + alpha) / config.tau
    xi_dot = -config.ell * xi + filter_error

    z2 = velocities - v - xi
    control = (
        -config.k2 * z2
        -0.5 * z2
        -0.5 * rho_hat * z2 * basis_norm_sq / (config.p2**2)
        - g2
        + v_dot
        + xi_dot
    ) / f2
    control = np.clip(control, -config.control_limit, config.control_limit)

    rho_hat_dot = (
        0.5
        * config.f0
        * config.gamma
        * (
            z1**2 * basis_norm_sq / (config.p1**2)
            + z2**2 * basis_norm_sq / (config.p2**2)
        )
        - config.c * rho_hat
    )
    rho_hat_dot = np.where(rho_hat <= 0.0, np.maximum(rho_hat_dot, 0.0), rho_hat_dot)

    snapshot = TheoryControllerSnapshot(
        leader_output=leader_y,
        outputs=outputs.copy(),
        tracking_error=tracking_error.copy(),
        z1=z1.copy(),
        z2=z2.copy(),
        alpha=alpha.copy(),
        v_dot=v_dot.copy(),
        xi_dot=xi_dot.copy(),
        filtered_command=v.copy(),
        compensation=xi.copy(),
        filter_error=filter_error.copy(),
        control=control.copy(),
        rho_hat=rho_hat.copy(),
        rho_hat_dot=rho_hat_dot.copy(),
        s1_basis_norm_sq=basis_norm_sq.copy(),
        s2_basis_norm_sq=basis_norm_sq.copy(),
    )
    return snapshot

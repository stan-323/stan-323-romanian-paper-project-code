from __future__ import annotations

import math
import unittest
from dataclasses import replace

import numpy as np

from src.config import make_config
from src.dynamics import follower_nonlinearities, leader_reference
from src.rbf import build_centers, evaluate_basis


class TheoryControllerTests(unittest.TestCase):
    def test_virtual_control_matches_second_order_paper_formula(self) -> None:
        from src.controller import compute_theory_controller_step

        base = make_config()
        config = replace(
            base,
            adjacency=np.array(
                [
                    [0.0, 0.8],
                    [0.4, 0.0],
                ],
                dtype=float,
            ),
            pinning=np.array([1.0, 0.0], dtype=float),
            num_agents=2,
            k1=10.0,
            p1=1.0,
        )

        x = np.array([[0.6, -0.2], [0.1, 0.4]], dtype=float)
        v = np.array([0.05, -0.02], dtype=float)
        xi = np.array([0.01, -0.03], dtype=float)
        rho_hat = np.array([0.2, 0.35], dtype=float)
        centers = build_centers()

        snapshot = compute_theory_controller_step(
            t=0.3,
            x=x,
            v=v,
            xi=xi,
            rho_hat=rho_hat,
            config=config,
            centers=centers,
        )

        leader_y, leader_y_dot, _ = leader_reference(0.3)
        outputs = x[:, 0]
        velocities = x[:, 1]
        local_error = (
            (config.degrees + config.pinning) * outputs
            - config.adjacency @ outputs
            - config.pinning * leader_y
        )
        basis_norm_sq = np.sum(evaluate_basis(x, centers, config.basis_width) ** 2, axis=1)
        f1, _, g1, _ = follower_nonlinearities(x)
        bg1_exact = (
            (config.degrees + config.pinning) * g1
            - config.adjacency @ (f1 * velocities + g1)
            - config.pinning * leader_y_dot
        )
        expected_alpha = (
            -config.k1 * local_error
            -0.5 * local_error
            -0.5 * rho_hat * local_error * basis_norm_sq / (config.p1**2)
            - bg1_exact
        ) / ((config.degrees + config.pinning) * f1)

        self.assertTrue(np.allclose(snapshot.z1, local_error))
        self.assertTrue(np.allclose(snapshot.alpha, expected_alpha))

    def test_actual_control_and_adaptation_match_paper_formula(self) -> None:
        from src.controller import compute_theory_controller_step

        config = replace(make_config(), control_limit=1.0e9)
        x = np.array(
            [
                [0.2, 0.7],
                [-0.1, -0.4],
                [0.4, 0.3],
                [-0.3, 0.2],
                [0.0, -0.6],
            ],
            dtype=float,
        )
        v = np.array([0.1, -0.05, 0.02, 0.12, -0.08], dtype=float)
        xi = np.array([0.03, -0.01, 0.04, -0.02, 0.05], dtype=float)
        rho_hat = np.array([0.1, 0.12, 0.14, 0.16, 0.18], dtype=float)
        centers = build_centers()

        snapshot = compute_theory_controller_step(
            t=0.0,
            x=x,
            v=v,
            xi=xi,
            rho_hat=rho_hat,
            config=config,
            centers=centers,
        )

        _, _, _, leader_y_ddot = 0, 0, 0, 0
        basis_norm_sq = np.sum(evaluate_basis(x, centers, config.basis_width) ** 2, axis=1)
        z2 = x[:, 1] - v - xi
        _, f2, _, g2 = follower_nonlinearities(x)
        expected_u = (
            -config.k2 * z2
            -0.5 * z2
            -0.5 * rho_hat * z2 * basis_norm_sq / (config.p2**2)
            - g2
            + snapshot.v_dot
            + snapshot.xi_dot
        ) / f2
        expected_rho_dot = (
            0.5 * config.f0 * config.gamma * (
                snapshot.z1**2 * snapshot.s1_basis_norm_sq / (config.p1**2)
                + z2**2 * snapshot.s2_basis_norm_sq / (config.p2**2)
            )
            - config.c * rho_hat
        )

        self.assertTrue(np.allclose(snapshot.z2, z2))
        self.assertTrue(np.allclose(snapshot.control, expected_u))
        self.assertTrue(np.allclose(snapshot.rho_hat_dot, expected_rho_dot))


if __name__ == "__main__":
    unittest.main()

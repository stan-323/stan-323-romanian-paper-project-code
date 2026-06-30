from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import SimulationConfig, make_config
from src.dynamics import follower_nonlinearities, leader_reference
from src.rbf import build_centers, evaluate_basis


@dataclass
class VariantArtifacts:
    time: np.ndarray
    tracking_error: np.ndarray
    controls: np.ndarray
    rho: np.ndarray


def _pack_state(x: np.ndarray, v: np.ndarray, xi: np.ndarray, rho: np.ndarray) -> np.ndarray:
    return np.concatenate((x.ravel(), v, xi, rho))


def _unpack_state(state: np.ndarray, num_agents: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_size = num_agents * 2
    v_size = num_agents
    xi_size = num_agents
    x = state[:x_size].reshape(num_agents, 2)
    v = state[x_size : x_size + v_size]
    xi = state[x_size + v_size : x_size + v_size + xi_size]
    rho = state[x_size + v_size + xi_size :]
    return x, v, xi, rho


def _controller_derivative(
    t: float,
    state: np.ndarray,
    config: SimulationConfig,
    centers: np.ndarray,
    *,
    use_adaptation: bool,
    use_compensation: bool,
    stress_disturbance: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    x, v, xi, rho_hat = _unpack_state(state, config.num_agents)
    leader_y, leader_y_dot, _ = leader_reference(t)
    f1, f2, g1, g2 = follower_nonlinearities(x)
    outputs = x[:, 0]
    velocities = x[:, 1]
    basis_values = evaluate_basis(x, centers, config.basis_width)
    basis_norm_sq = np.sum(basis_values**2, axis=1)
    denominator = config.degrees + config.pinning

    z1 = denominator * outputs - config.adjacency @ outputs - config.pinning * leader_y
    bg1_exact = denominator * g1 - config.adjacency @ (f1 * velocities + g1) - config.pinning * leader_y_dot

    rho_for_control = rho_hat if use_adaptation else np.zeros_like(rho_hat)
    alpha = (
        -config.k1 * z1
        -0.5 * z1
        -0.5 * rho_for_control * z1 * basis_norm_sq / (config.p1**2)
        - bg1_exact
    ) / (denominator * f1)

    filter_error = v - alpha
    v_dot = (-v + alpha) / config.tau
    if use_compensation:
        xi_dot = -config.ell * xi + filter_error
        z2 = velocities - v - xi
    else:
        xi_dot = np.zeros_like(xi)
        z2 = velocities - v

    control = (
        -config.k2 * z2
        -0.5 * z2
        -0.5 * rho_for_control * z2 * basis_norm_sq / (config.p2**2)
        - g2
        + v_dot
        + (xi_dot if use_compensation else 0.0)
    ) / f2
    control = np.clip(control, -config.control_limit, config.control_limit)

    if use_adaptation:
        rho_dot = (
            0.5
            * config.f0
            * config.gamma
            * (z1**2 * basis_norm_sq / (config.p1**2) + z2**2 * basis_norm_sq / (config.p2**2))
            - config.c * rho_hat
        )
        rho_dot = np.where(rho_hat <= 0.0, np.maximum(rho_dot, 0.0), rho_dot)
    else:
        rho_dot = np.zeros_like(rho_hat)

    if stress_disturbance:
        agent_phase = np.arange(1, config.num_agents + 1, dtype=float)
        d1 = 0.18 * np.sin(1.3 * t + 0.4 * agent_phase)
        d2 = 0.25 * np.cos(1.7 * t + 0.3 * agent_phase)
    else:
        d1 = np.zeros(config.num_agents)
        d2 = np.zeros(config.num_agents)

    x_dot = np.column_stack((f1 * velocities + g1 + d1, f2 * control + g2 + d2))
    derivative = _pack_state(x_dot, v_dot, xi_dot, rho_dot)
    snapshot = {
        "tracking_error": outputs - leader_y,
        "controls": control,
        "rho": rho_hat,
    }
    return derivative, snapshot


def _rk4_step(
    t: float,
    state: np.ndarray,
    dt: float,
    config: SimulationConfig,
    centers: np.ndarray,
    *,
    use_adaptation: bool,
    use_compensation: bool,
    stress_disturbance: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    kwargs = {
        "use_adaptation": use_adaptation,
        "use_compensation": use_compensation,
        "stress_disturbance": stress_disturbance,
    }
    k1, snapshot = _controller_derivative(t, state, config, centers, **kwargs)
    k2, _ = _controller_derivative(t + 0.5 * dt, state + 0.5 * dt * k1, config, centers, **kwargs)
    k3, _ = _controller_derivative(t + 0.5 * dt, state + 0.5 * dt * k2, config, centers, **kwargs)
    k4, _ = _controller_derivative(t + dt, state + dt * k3, config, centers, **kwargs)
    next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    x, v, xi, rho = _unpack_state(next_state, config.num_agents)
    next_state = _pack_state(x, v, xi, np.maximum(rho, 0.0))
    return next_state, snapshot


def simulate_variant(
    config: SimulationConfig,
    *,
    use_adaptation: bool,
    use_compensation: bool,
    stress_disturbance: bool,
) -> VariantArtifacts:
    centers = build_centers()
    state = _pack_state(
        config.initial_states.copy(),
        np.zeros(config.num_agents),
        np.zeros(config.num_agents),
        np.full(config.num_agents, config.rho0),
    )
    time = np.linspace(0.0, config.horizon, config.steps + 1)
    tracking_error = np.zeros((time.size, config.num_agents))
    controls = np.zeros_like(tracking_error)
    rho = np.zeros_like(tracking_error)

    for index, t in enumerate(time[:-1]):
        state, snapshot = _rk4_step(
            t,
            state,
            config.dt,
            config,
            centers,
            use_adaptation=use_adaptation,
            use_compensation=use_compensation,
            stress_disturbance=stress_disturbance,
        )
        tracking_error[index] = snapshot["tracking_error"]
        controls[index] = snapshot["controls"]
        rho[index] = snapshot["rho"]

    _, final_snapshot = _controller_derivative(
        time[-1],
        state,
        config,
        centers,
        use_adaptation=use_adaptation,
        use_compensation=use_compensation,
        stress_disturbance=stress_disturbance,
    )
    tracking_error[-1] = final_snapshot["tracking_error"]
    controls[-1] = final_snapshot["controls"]
    rho[-1] = final_snapshot["rho"]
    return VariantArtifacts(time=time, tracking_error=tracking_error, controls=controls, rho=rho)


def summarize(name: str, artifacts: VariantArtifacts, *, adaptive_dimension_per_agent: int) -> dict[str, str]:
    time = artifacts.time
    err = artifacts.tracking_error
    controls = artifacts.controls
    steady = time >= (time[-1] - 5.0)
    rms_all = float(np.sqrt(np.mean(err**2)))
    rms_steady = float(np.sqrt(np.mean(err[steady] ** 2)))
    peak = float(np.max(np.abs(err)))
    control_energy = float(np.trapezoid(np.sum(controls**2, axis=1), time))
    return {
        "variant": name,
        "rms_tracking_error": f"{rms_all:.4f}",
        "steady_rms_error_last_5s": f"{rms_steady:.4f}",
        "peak_tracking_error": f"{peak:.4f}",
        "control_energy": f"{control_energy:.2f}",
        "adaptive_dimension_per_agent": str(adaptive_dimension_per_agent),
    }


def main() -> None:
    config = make_config()
    variants = [
        ("Proposed CFB + compensation + single-parameter learning", True, True, 1),
        ("Without neural adaptive term", False, True, 0),
        ("Without auxiliary error compensation", True, False, 1),
    ]
    rows = []
    for name, use_adaptation, use_compensation, dim in variants:
        artifacts = simulate_variant(
            config,
            use_adaptation=use_adaptation,
            use_compensation=use_compensation,
            stress_disturbance=True,
        )
        rows.append(summarize(name, artifacts, adaptive_dimension_per_agent=dim))

    out = config.results_dir / "comparison_metrics.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        print(row)
    print(out)


if __name__ == "__main__":
    main()

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SimulationConfig
from .controller import compute_theory_controller_step
from .dynamics import follower_nonlinearities
from .rbf import build_centers


@dataclass
class SimulationArtifacts:
    time: np.ndarray
    outputs: np.ndarray
    leader: np.ndarray
    tracking_error: np.ndarray
    local_error: np.ndarray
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


def _state_derivative(
    t: float,
    state: np.ndarray,
    config: SimulationConfig,
    centers: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    x, v, xi, rho_hat = _unpack_state(state, config.num_agents)
    snapshot = compute_theory_controller_step(
        t=t,
        x=x,
        v=v,
        xi=xi,
        rho_hat=rho_hat,
        config=config,
        centers=centers,
    )
    f1, f2, g1, g2 = follower_nonlinearities(x)
    x_dot = np.column_stack((f1 * x[:, 1] + g1, f2 * snapshot.control + g2))

    derivative = _pack_state(x_dot, snapshot.v_dot, snapshot.xi_dot, snapshot.rho_hat_dot)
    snapshot = {
        "leader": snapshot.leader_output,
        "outputs": snapshot.outputs,
        "tracking_error": snapshot.tracking_error,
        "local_error": snapshot.z1,
        "controls": snapshot.control,
        "rho": snapshot.rho_hat,
    }
    return derivative, snapshot


def _rk4_step(
    t: float,
    state: np.ndarray,
    dt: float,
    config: SimulationConfig,
    centers: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    k1, snapshot = _state_derivative(t, state, config, centers)
    k2, _ = _state_derivative(t + 0.5 * dt, state + 0.5 * dt * k1, config, centers)
    k3, _ = _state_derivative(t + 0.5 * dt, state + 0.5 * dt * k2, config, centers)
    k4, _ = _state_derivative(t + dt, state + dt * k3, config, centers)
    next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    x, v, xi, rho = _unpack_state(next_state, config.num_agents)
    rho = np.maximum(rho, 0.0)
    next_state = _pack_state(x, v, xi, rho)
    return next_state, snapshot


def simulate_system(config: SimulationConfig) -> SimulationArtifacts:
    centers = build_centers()
    initial_x = config.initial_states.copy()
    initial_v = np.zeros(config.num_agents)
    initial_xi = np.zeros(config.num_agents)
    initial_rho = np.full(config.num_agents, config.rho0)

    state = _pack_state(initial_x, initial_v, initial_xi, initial_rho)
    time = np.linspace(0.0, config.horizon, config.steps + 1)

    outputs = np.zeros((time.size, config.num_agents))
    tracking_error = np.zeros_like(outputs)
    local_error = np.zeros_like(outputs)
    controls = np.zeros_like(outputs)
    rho = np.zeros_like(outputs)
    leader = np.zeros(time.size)

    for index, t in enumerate(time[:-1]):
        state, snapshot = _rk4_step(t, state, config.dt, config, centers)
        outputs[index] = snapshot["outputs"]
        tracking_error[index] = snapshot["tracking_error"]
        local_error[index] = snapshot["local_error"]
        controls[index] = snapshot["controls"]
        rho[index] = snapshot["rho"]
        leader[index] = snapshot["leader"]

    _, final_snapshot = _state_derivative(time[-1], state, config, centers)
    outputs[-1] = final_snapshot["outputs"]
    tracking_error[-1] = final_snapshot["tracking_error"]
    local_error[-1] = final_snapshot["local_error"]
    controls[-1] = final_snapshot["controls"]
    rho[-1] = final_snapshot["rho"]
    leader[-1] = final_snapshot["leader"]

    return SimulationArtifacts(
        time=time,
        outputs=outputs,
        leader=leader,
        tracking_error=tracking_error,
        local_error=local_error,
        controls=controls,
        rho=rho,
    )


def save_artifacts(artifacts: SimulationArtifacts, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        time=artifacts.time,
        outputs=artifacts.outputs,
        leader=artifacts.leader,
        tracking_error=artifacts.tracking_error,
        local_error=artifacts.local_error,
        controls=artifacts.controls,
        rho=artifacts.rho,
    )
    return path

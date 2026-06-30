from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from .config import SimulationConfig
from .simulate import SimulationArtifacts


plt.rcParams["font.family"] = "STIXGeneral"
plt.rcParams["mathtext.fontset"] = "stix"


def _apply_axes_style(ax: plt.Axes) -> None:
    ax.grid(True, linestyle=":", linewidth=1.0, color="#c8ccd1")
    for spine in ax.spines.values():
        spine.set_linewidth(2.2)
    ax.tick_params(width=2.2, length=12, labelsize=22, pad=10)


def plot_results(
    artifacts: SimulationArtifacts,
    config: SimulationConfig,
) -> dict[str, Path]:
    config.results_dir.mkdir(parents=True, exist_ok=True)
    time = artifacts.time
    paths: dict[str, Path] = {}
    colors = ["#1f4254", "#f8be4b", "#a9c4cf", "#4d8397", "#c62017"]
    labels = ["F1", "F2", "F3", "F4", "F5"]

    fig1, ax1 = plt.subplots(figsize=(13, 8))
    for idx in range(config.num_agents):
        ax1.plot(time, artifacts.outputs[:, idx], linewidth=3.0, color=colors[idx], label=labels[idx])
    ax1.plot(time, artifacts.leader, "k--", linewidth=4.0, label=r"Leader $y_d$")
    ax1.set_xlabel("Time (s)", fontsize=32)
    ax1.set_ylabel("Output $y$", fontsize=32)
    ax1.set_title(r"Tracking Performance ($y_i$ vs $y_d$)", fontsize=40, pad=22)
    _apply_axes_style(ax1)
    ax1.legend(loc="upper center", ncol=3, fontsize=28, frameon=False)
    fig1.tight_layout()
    paths["fig1"] = config.results_dir / "fig1.png"
    fig1.savefig(paths["fig1"], dpi=220)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(13, 8))
    for idx in range(config.num_agents):
        ax2.plot(time, artifacts.tracking_error[:, idx], linewidth=3.0, color=colors[idx], label=labels[idx])
    ax2.axhline(0.0, color="black", linestyle=":", linewidth=3.0)
    ax2.set_xlabel("Time (s)", fontsize=32)
    ax2.set_ylabel(r"Tracking Error $e_i$", fontsize=32)
    ax2.set_title(r"Tracking Error ($e_i$)", fontsize=40, pad=22)
    _apply_axes_style(ax2)
    ax2.legend(loc="upper center", ncol=3, fontsize=28, frameon=False)

    inset = inset_axes(ax2, width="45%", height="28%", loc="lower center", borderpad=2.2)
    zoom_mask = time <= 3.0
    for idx in range(config.num_agents):
        inset.plot(
            time[zoom_mask],
            artifacts.tracking_error[zoom_mask, idx],
            linewidth=2.2,
            color=colors[idx],
        )
    inset.axhline(0.0, color="black", linestyle=":", linewidth=2.0)
    inset.set_xlim(0.0, 3.0)
    inset.set_ylim(-0.25, 0.25)
    _apply_axes_style(inset)
    inset.tick_params(width=2.0, length=10, labelsize=18, pad=6)
    fig2.subplots_adjust(left=0.11, right=0.98, bottom=0.12, top=0.86)
    paths["fig2"] = config.results_dir / "fig2.png"
    fig2.savefig(paths["fig2"], dpi=220)
    plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(13, 8))
    for idx in range(config.num_agents):
        ax3.plot(time, artifacts.controls[:, idx], linewidth=3.0, color=colors[idx], label=labels[idx])
    ax3.set_xlabel("Time (s)", fontsize=32)
    ax3.set_ylabel(r"Control Input $u_i$", fontsize=32)
    ax3.set_title("Follower Control Inputs", fontsize=40, pad=22)
    _apply_axes_style(ax3)
    ax3.legend(loc="upper center", ncol=3, fontsize=28, frameon=False)
    fig3.tight_layout()
    paths["fig3"] = config.results_dir / "fig3.png"
    fig3.savefig(paths["fig3"], dpi=220)
    plt.close(fig3)

    fig4, ax4 = plt.subplots(figsize=(13, 8))
    short_mask = time <= 5.0
    for idx in range(config.num_agents):
        ax4.plot(
            time[short_mask],
            artifacts.rho[short_mask, idx],
            linewidth=3.0,
            color=colors[idx],
            label=rf"$\hat{{\rho}}_{idx + 1}$",
        )
    ax4.set_xlim(0.0, 5.0)
    ax4.set_xlabel("Time(s)", fontsize=32)
    _apply_axes_style(ax4)
    ax4.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    ax4.yaxis.get_offset_text().set_size(26)
    ax4.legend(loc="upper right", fontsize=28, frameon=True, fancybox=False, edgecolor="black")
    fig4.tight_layout()
    paths["fig4"] = config.results_dir / "fig4.png"
    fig4.savefig(paths["fig4"], dpi=220)
    plt.close(fig4)

    return paths

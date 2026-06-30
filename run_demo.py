from pathlib import Path

from src.config import make_config
from src.plot_results import plot_results
from src.simulate import save_artifacts, simulate_system


def main() -> None:
    config = make_config()
    artifacts = simulate_system(config)
    output_paths = plot_results(artifacts, config)
    data_path = save_artifacts(artifacts, config.results_dir / "simulation_data.npz")

    print(" demo completed.")
    print(f"Data: {data_path}")
    for label, path in output_paths.items():
        print(f"{label}: {Path(path)}")


if __name__ == "__main__":
    main()

This folder contains a runnable theory-faithful experiment demo for the manuscript:

`Distributed Command-Filtered Adaptive Neural Consensus Tracking for Non-Strict Feedback Multi-Agent Systems with Single-Parameter Learning`

## What this code does

- Recreates the paper's simulation setting with `1` leader and `5` heterogeneous followers.
- Uses the same directed communication graph, leader reference, follower nonlinear dynamics, and a single scalar adaptive quantity per agent.
- Implements the second-order command-filtered controller around `z1`, `z2`, the filtered virtual signal `v`, the compensator state `xi`, and the scalar adaptive law `rho_hat`.
- Provides a reproducible stress-test comparison through `run_comparison.py`.
- Generates four figures that mirror the paper's simulation outputs:
  - `fig1.png`: follower outputs and leader reference
  - `fig2.png`: direct tracking errors `y_i - y_d`
  - `fig3.png`: control inputs
  - `fig4.png`: aggregated adaptive parameters

## Paper-to-code note

The short-paper manuscript compresses several derivation details into lumped unknown terms. In this code, the experiment keeps the same CFB state structure and scalar adaptive law, while evaluating the known simulation nonlinearities directly inside the controller step so the closed-loop experiment remains stable and reproduces the intended tracking behavior.

The comparison script adds bounded unmodeled plant disturbances and evaluates ablated controller variants. It is intended to support the reviewer-requested reproducibility and quantitative comparison; it is not a separate proof of optimality.



## Run

From `E:\Codex_Project\罗马尼亚投稿\project_code`:

```powershell
& 'C:\Users\Lenovo\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' .\run_demo.py
```

If the bundled Python runtime does not include `matplotlib`, use a Python environment with `numpy` and `matplotlib` installed, for example:

```powershell
python .\run_demo.py
```

To reproduce the quantitative comparison:

```powershell
python .\run_comparison.py
```

## Output

The script writes these files to `E:\Codex_Project\罗马尼亚投稿\project_code\results`:

- `fig1.png`
- `fig2.png`
- `fig3.png`
- `fig4.png`
- `simulation_data.npz`
- `comparison_metrics.csv`

## Dependencies

The code only needs:

- `numpy`
- `matplotlib`

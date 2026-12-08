from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def policy_maps(policies, space, path):
    figure, axes = plt.subplots(
        1, len(policies), figsize=(11, 3.2), sharey=True, layout="constrained", squeeze=False
    )
    for axis, (label, policy) in zip(axes[0], policies.items(), strict=True):
        grid = policy.reshape(space.actions, space.price_bins, 2, 3)[space.inventory_cap // 2]
        panel = axis.imshow(
            grid.reshape(space.price_bins, 6).T,
            aspect="auto",
            origin="lower",
            vmin=0,
            vmax=space.inventory_cap,
            cmap="viridis",
        )
        axis.set_title(label)
        axis.set_xlabel("Price bin")
        axis.set_yticks(
            range(6),
            ["Low / down", "Low / flat", "Low / up", "High / down", "High / flat", "High / up"],
        )
    figure.colorbar(panel, ax=axes[0], label="Target inventory", shrink=0.85)
    figure.savefig(path)
    plt.close(figure)


def training_curves(traces, path):
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    for label, trace in traces.items():
        axes[0].plot(trace[:, 0], trace[:, 2], label=label)
        axes[1].plot(trace[:, 0], trace[:, 3] * 100, label=label)
    axes[0].set_ylabel("Optimal Bellman residual")
    axes[1].set_ylabel("Visited state-action pairs (%)")
    for axis in axes:
        axis.set_xlabel("Training steps")
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    figure.savefig(path)
    plt.close(figure)


def equity_curves(paths, path, initial_capital=10000):
    figure, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, layout="constrained")
    for label, trajectory in paths.items():
        dates = trajectory.index.insert(0, trajectory.execution_date.iloc[0])
        equity = np.r_[initial_capital, trajectory.equity.to_numpy()]
        axes[0].plot(dates, equity, label=label)
        axes[1].plot(dates, 100 * (equity / np.maximum.accumulate(equity) - 1))
    axes[0].set_ylabel("Equity (USD)")
    axes[1].set_ylabel("Drawdown (%)")
    axes[0].legend(ncol=3, fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.savefig(path)
    plt.close(figure)


def grid_comparison(diagnostics, path):
    figure, axis = plt.subplots(figsize=(6, 2.8), layout="constrained")
    axis.bar(
        diagnostics.keys(),
        [100 * value["flat_probability"] for value in diagnostics.values()],
        color=["#8e5e6f", "#237d8b"],
    )
    axis.set_ylabel("Unchanged-price probability (%)")
    axis.set_ylim(0, 105)
    figure.savefig(Path(path))
    plt.close(figure)

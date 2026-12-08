import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {
    "buy_hold": "Buy and hold",
    "cash": "Cash",
    "trend_200": "200-day trend",
    "vol_target": "Volatility target",
    "exact": "Exact tabular model",
    "q_learning": "Balanced Q-learning",
    "sarsa": "Balanced SARSA",
    "double_dqn": "Double DQN",
    "long_double_dqn": "Longer Double DQN",
    "pooled_double_dqn": "Pooled-data Double DQN",
}


def plot_validation(results):
    results = Path(results)
    summary = pd.read_csv(results / "validation_summary.csv").sort_values("log_return")
    values = summary.annualized_excess_growth.to_numpy() * 100
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axis.barh([LABELS[name] for name in summary.family], values, color="#237d8b")
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Annualized relative wealth growth vs buy-and-hold (%)")
    axis.set_title("Chronological validation: net performance relative to SPY")
    figure.savefig(results / "validation_comparison.pdf", bbox_inches="tight")
    plt.close(figure)
    metrics = pd.read_csv(results / "validation_metrics.csv")
    deployed = metrics.loc[metrics.seed < 0]
    table = deployed.pivot(index="family", columns="fold", values="total_return")
    differences = table.subtract(table.loc["buy_hold"], axis=1) * 100
    order = summary.family.tolist()[::-1]
    figure, axis = plt.subplots(figsize=(10, 5), layout="constrained")
    data = differences.loc[order].to_numpy()
    maximum = max(float(np.max(abs(data))), 1)
    panel = axis.imshow(data, cmap="BrBG", aspect="auto", vmin=-maximum, vmax=maximum)
    axis.set_yticks(range(len(order)), [LABELS[name] for name in order])
    axis.set_xticks(range(6), ["2004-07", "2008-11", "2012-15", "2016-18", "2019-21", "2022-25"])
    axis.set_xlabel("Validation window")
    axis.set_title("Net return minus buy-and-hold (percentage points)")
    for row in range(len(order)):
        for column in range(data.shape[1]):
            axis.text(
                column,
                row,
                f"{data[row, column]:+.1f}",
                ha="center",
                va="center",
                color="white" if abs(data[row, column]) > maximum * 0.6 else "black",
            )
    figure.colorbar(panel, ax=axis, label="Percentage points")
    figure.savefig(results / "validation_windows.pdf", bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/v3")
    plot_validation(parser.parse_args().results)

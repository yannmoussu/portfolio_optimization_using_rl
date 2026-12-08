import json
from pathlib import Path

import pandas as pd

LABELS = {
    "q_learning": "Q-learning",
    "sarsa": "SARSA",
    "value_iteration": "Value iteration",
    "buy_hold": "Buy and hold",
    "cash": "Cash",
    "no_trade": "No trade",
    "threshold": "Price thresholds",
    "vol_target": "Volatility target",
}


def tabular(headers, rows, specification):
    lines = [
        rf"\begin{{tabular}}{{{specification}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def generate_tables(results="results", report="report"):
    results, report = Path(results), Path(report)
    generated = report / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((results / "run_manifest.json").read_text())
    historical = manifest["historical_results"]
    synthetic = pd.read_csv(results / "synthetic_summary.csv")
    rows = []
    for _, row in synthetic.iterrows():
        rows.append(
            [
                row.reward,
                LABELS[row.algorithm],
                f"{row.discounted_reward:.2f} $\\pm$ {row.ci95_half_width:.2f}",
                f"{row.optimality_gap:.2f}",
                f"{100 * row.weighted_agreement:.1f}",
            ]
        )
    (generated / "synthetic.tex").write_text(
        tabular(["Reward", "Policy", "$J$ and seed CI", "Gap", "Agreement (\\%)"], rows, "llrrr")
    )
    metrics = pd.read_csv(results / "historical_summary.csv")
    rows = [
        [
            LABELS[row.algorithm],
            f"{row.net_pnl:.2f}",
            f"{100 * row.total_return:.2f}",
            f"{row.sharpe:.2f}",
            f"{100 * row.max_drawdown:.2f}",
            f"{row.costs:.2f}",
            f"{row.mean_inventory:.2f}",
        ]
        for _, row in metrics.iterrows()
    ]
    (generated / "historical.tex").write_text(
        tabular(
            [
                "Policy",
                "P\\&L (\\$)",
                "Return (\\%)",
                "Sharpe",
                "MDD (\\%)",
                "Fees (\\$)",
                "$E[q]$",
            ],
            rows,
            "lrrrrrr",
        )
    )
    validation = pd.read_csv(results / "validation_metrics.csv")
    scores = validation.groupby(["algorithm", "reward_variant"]).sharpe.mean()
    rows = [
        [
            LABELS[name],
            f"{scores.loc[(name, 'R2')]:.3f}",
            f"{scores.loc[(name, 'R3')]:.3f}",
            historical["selection"][name],
        ]
        for name in ("q_learning", "sarsa", "value_iteration")
    ]
    (generated / "selection.tex").write_text(
        tabular(["Algorithm", "R2 Sharpe", "R3 Sharpe", "Selected"], rows, "lrrl")
    )
    rows = [
        [name.capitalize(), split["decision_start"], split["decision_end"], str(split["rows"])]
        for name, split in historical["splits"].items()
    ]
    (generated / "splits.tex").write_text(
        tabular(["Split", "First decision", "Last decision", "Transitions"], rows, "lllr")
    )
    raw_synthetic = pd.read_csv(results / "synthetic_metrics.csv")
    rows = []
    for name in ("q_learning", "sarsa"):
        group = raw_synthetic.loc[
            (raw_synthetic.reward == "R3") & (raw_synthetic.algorithm == name)
        ]
        rows.append(
            [
                LABELS[name],
                f"{100 * (1 - group.unvisited_fraction.mean()):.1f}",
                f"{group.mean_visits.mean():.1f}",
                f"{group.mean_inventory.mean():.2f}",
                f"{100 * group.trade_frequency.mean():.1f}",
            ]
        )
    (generated / "coverage.tex").write_text(
        tabular(
            ["Algorithm", "Coverage (\\%)", "Mean visits", "$E[q]$", "Trade days (\\%)"],
            rows,
            "lrrrr",
        )
    )
    costs = pd.read_csv(results / "historical_cost_sensitivity.csv")
    rows = []
    for name in ("q_learning", "sarsa", "value_iteration", "buy_hold"):
        group = costs.loc[costs.algorithm == name].set_index("cost_bps")
        rows.append([LABELS[name]] + [f"{group.loc[bps, 'net_pnl']:.2f}" for bps in (0, 5, 10, 20)])
    (generated / "costs.tex").write_text(
        tabular(["Policy", "0 bp", "5 bp", "10 bp", "20 bp"], rows, "lrrrr")
    )
    subperiods = pd.read_csv(results / "historical_subperiods.csv")
    years = sorted(subperiods.year.unique())
    rows = []
    for name in ("q_learning", "sarsa", "value_iteration", "buy_hold"):
        group = subperiods.loc[subperiods.algorithm == name].set_index("year")
        rows.append(
            [LABELS[name]] + [f"{100 * group.loc[year, 'total_return']:.2f}" for year in years]
        )
    (generated / "subperiods.tex").write_text(
        tabular(["Policy"] + [str(year) for year in years], rows, "l" + "r" * len(years))
    )
    diagnostics = manifest["synthetic_results"]["grid"]
    macros = {
        "TrainingSteps": f"{manifest['training']['steps']:,}",
        "SeedCount": len(manifest["seeds"]),
        "ReferenceFlat": f"{100 * diagnostics['Reference grid']['flat_probability']:.2f}",
        "RefinedFlat": f"{100 * diagnostics['Refined grid']['flat_probability']:.2f}",
        "RefinedBoundary": f"{100 * diagnostics['Refined grid']['boundary_probability']:.2f}",
        "SigmaLow": f"{100 * historical['calibration']['sigma'][0]:.3f}",
        "SigmaHigh": f"{100 * historical['calibration']['sigma'][1]:.3f}",
        "ReferencePrice": f"{historical['calibration']['reference_price']:.2f}",
        "UnseenStates": len(historical["calibration"]["unseen_market_states"]),
        "VolatilityThreshold": f"{100 * historical['discretization']['volatility_threshold']:.3f}",
        "DataRows": historical["provenance"].get("rows", "unknown"),
        "DataHashPrefix": historical["data_sha256"][:16],
        "QLearningPnL": f"{metrics.set_index('algorithm').loc['q_learning', 'net_pnl']:.2f}",
        "SarsaPnL": f"{metrics.set_index('algorithm').loc['sarsa', 'net_pnl']:.2f}",
        "BuyHoldPnL": f"{metrics.set_index('algorithm').loc['buy_hold', 'net_pnl']:.2f}",
    }
    (generated / "macros.tex").write_text(
        "\n".join(rf"\newcommand{{\{name}}}{{{value}}}" for name, value in macros.items()) + "\n"
    )
    print(f"Generated report tables in {generated}")


if __name__ == "__main__":
    generate_tables()

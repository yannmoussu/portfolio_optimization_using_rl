import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from portfolio_rl.backtest import backtest, performance
from portfolio_rl.data import (
    chronological_split,
    empirical_model,
    file_hash,
    load_prices,
    prepare_transitions,
)
from portfolio_rl.learning import (
    TrainingConfig,
    heuristic_policies,
    policy_diagnostics,
    train,
)
from portfolio_rl.mdp import (
    Reward,
    StateSpace,
    SyntheticConfig,
    grid_diagnostics,
    synthetic_model,
    value_iteration,
)
from portfolio_rl.plots import (
    equity_curves,
    grid_comparison,
    policy_maps,
    training_curves,
)


def reward_variants():
    return {"R2": Reward(risk=0), "R3": Reward(risk=0.001)}


def synthetic_experiment(output, config, seeds):
    space = StateSpace()
    records, traces, snapshots = [], {}, {}
    for label, reward in reward_variants().items():
        model = synthetic_model(space, reward)
        exact, values, iterations = value_iteration(model)
        policies = {"value_iteration": exact, **heuristic_policies(space, 0.02, 0.05)}
        for name, policy in policies.items():
            records.append(
                {
                    "reward": label,
                    "algorithm": name,
                    "seed": -1,
                    "vi_iterations": iterations,
                    **policy_diagnostics(model, policy, values, exact),
                }
            )
        maps = {"Value iteration": exact}
        for algorithm in ("q_learning", "sarsa"):
            for seed in seeds:
                print(f"Synthetic {label}: {algorithm}, seed {seed}", flush=True)
                learned = train(model, algorithm, seed, config)
                metrics = policy_diagnostics(model, learned["policy"], values, exact)
                records.append(
                    {
                        "reward": label,
                        "algorithm": algorithm,
                        "seed": seed,
                        "unvisited_fraction": float((learned["visits"] == 0).mean()),
                        "mean_visits": float(learned["visits"].mean()),
                        **metrics,
                    }
                )
                snapshots[f"synthetic_{label}_{algorithm}_{seed}"] = learned["q_values"]
                if seed == seeds[0]:
                    maps[algorithm] = learned["policy"]
                    traces[f"{label} / {algorithm}"] = learned["trace"]
        policy_maps(maps, space, output / f"synthetic_policy_{label}.pdf")
    frame = pd.DataFrame(records)
    frame.to_csv(output / "synthetic_metrics.csv", index=False)
    summary = []
    for (reward, algorithm), group in frame.groupby(["reward", "algorithm"]):
        values = group.discounted_reward
        interval = float(t.ppf(0.975, len(values) - 1) * values.sem()) if len(values) > 1 else 0
        summary.append(
            {
                "reward": reward,
                "algorithm": algorithm,
                "discounted_reward": float(values.mean()),
                "ci95_half_width": interval,
                "optimality_gap": float(group.optimality_gap.mean()),
                "weighted_agreement": float(group.weighted_agreement.mean()),
            }
        )
    pd.DataFrame(summary).to_csv(output / "synthetic_summary.csv", index=False)
    training_curves(traces, output / "training_curves.pdf")
    for name, trace in traces.items():
        pd.DataFrame(trace, columns=["step", "epsilon", "bellman_residual", "coverage"]).to_csv(
            output / f"trace_{name.replace(' / ', '_')}.csv", index=False
        )
    diagnostics = {
        "Reference grid": grid_diagnostics(
            synthetic_model(config=SyntheticConfig(price_min=1, price_max=10, impact=0.3))
        ),
        "Refined grid": grid_diagnostics(synthetic_model()),
    }
    grid_comparison(diagnostics, output / "grid_diagnostic.pdf")
    sensitivity = []
    sweeps = {
        "risk": [0, 0.0005, 0.001, 0.002],
        "proportional": [0, 0.0005, 0.001, 0.002],
        "gamma": [0.90, 0.95, 0.99],
    }
    for parameter, candidates in sweeps.items():
        for candidate in candidates:
            reward = (
                replace(Reward(), **{parameter: candidate}) if parameter != "gamma" else Reward()
            )
            model = synthetic_model(
                reward=reward, gamma=candidate if parameter == "gamma" else 0.95
            )
            policy, values, _ = value_iteration(model)
            sensitivity.append(
                {
                    "parameter": parameter,
                    "value": candidate,
                    **policy_diagnostics(model, policy, values, policy),
                }
            )
    pd.DataFrame(sensitivity).to_csv(output / "synthetic_sensitivity.csv", index=False)
    return {
        "grid": diagnostics,
        "reward_variants": {k: asdict(v) for k, v in reward_variants().items()},
        "sensitivity_evaluations": len(sensitivity),
    }, snapshots


def historical_experiment(data_path, output, config, seeds):
    prices = load_prices(data_path)
    if (prices.index[-1] - prices.index[0]).days < 3652:
        raise ValueError("The historical experiment requires at least ten years of data")
    space = StateSpace()
    transitions, discretizer = prepare_transitions(prices, space)
    training, validation, test = chronological_split(transitions)
    candidates, validation_rows, snapshots = [], [], {}
    model_metadata = None
    for label, reward in reward_variants().items():
        model, metadata = empirical_model(training, space, reward)
        model_metadata = metadata
        exact, _, _ = value_iteration(model)
        candidates.append(("value_iteration", label, -1, exact))
        for algorithm in ("q_learning", "sarsa"):
            for seed in seeds:
                print(f"Historical {label}: {algorithm}, seed {seed}", flush=True)
                learned = train(model, algorithm, seed, config)
                candidates.append((algorithm, label, seed, learned["policy"]))
                snapshots[f"historical_{label}_{algorithm}_{seed}"] = learned["q_values"]
    for algorithm, label, seed, policy in candidates:
        path = backtest(validation, policy, space, reward_variants()[label])
        validation_rows.append(
            {"algorithm": algorithm, "reward_variant": label, "seed": seed, **performance(path)}
        )
    validation_frame = pd.DataFrame(validation_rows)
    validation_frame.to_csv(output / "validation_metrics.csv", index=False)
    scores = validation_frame.groupby(["algorithm", "reward_variant"]).sharpe.mean()
    selection = {
        algorithm: str(scores.loc[algorithm].idxmax())
        for algorithm in ("q_learning", "sarsa", "value_iteration")
    }
    selected = [(a, r, s, p) for a, r, s, p in candidates if selection[a] == r]
    benchmarks = heuristic_policies(space, *model_metadata["sigma"])
    selected.extend(
        (name, "R3", -1, policy) for name, policy in benchmarks.items() if name != "no_trade"
    )
    records, paths, representative = [], {}, {}
    for algorithm, label, seed, policy in selected:
        path = backtest(test, policy, space, reward_variants()[label])
        records.append(
            {"algorithm": algorithm, "reward_variant": label, "seed": seed, **performance(path)}
        )
        path.to_csv(output / f"backtest_{algorithm}_{seed}.csv", float_format="%.10f")
        if seed in (-1, seeds[0]):
            paths[algorithm] = path
            representative[algorithm] = (label, policy)
            snapshots[f"selected_policy_{algorithm}"] = policy
    metrics = pd.DataFrame(records)
    metrics.to_csv(output / "historical_metrics.csv", index=False)
    summary = metrics.groupby("algorithm").mean(numeric_only=True).reset_index()
    summary["sharpe_seed_std"] = summary.algorithm.map(
        metrics.groupby("algorithm").sharpe.std().fillna(0)
    )
    summary.to_csv(output / "historical_summary.csv", index=False)
    equity_curves(paths, output / "historical_equity.pdf")
    policy_maps(
        {name: representative[name][1] for name in ("value_iteration", "q_learning", "sarsa")},
        space,
        output / "historical_policy.pdf",
    )
    sensitivities, subperiods = [], []
    for algorithm, (label, policy) in representative.items():
        for bps in (0, 5, 10, 20):
            reward = replace(reward_variants()[label], proportional=bps / 10000)
            sensitivities.append(
                {
                    "algorithm": algorithm,
                    "cost_bps": bps,
                    **performance(backtest(test, policy, space, reward)),
                }
            )
        path = paths[algorithm]
        for year, group in path.groupby(path.index.year):
            initial = float(group.equity.iloc[0] - group.net_pnl.iloc[0])
            subperiods.append(
                {"algorithm": algorithm, "year": int(year), **performance(group, initial)}
            )
    pd.DataFrame(sensitivities).to_csv(output / "historical_cost_sensitivity.csv", index=False)
    pd.DataFrame(subperiods).to_csv(output / "historical_subperiods.csv", index=False)
    split_metadata = {
        name: {
            "decision_start": str(frame.index.min().date()),
            "decision_end": str(frame.index.max().date()),
            "last_exit": str(frame.exit_date.max().date()),
            "rows": len(frame),
        }
        for name, frame in (("training", training), ("validation", validation), ("test", test))
    }
    data_manifest = Path(data_path).with_suffix(".json")
    provenance = json.loads(data_manifest.read_text()) if data_manifest.exists() else {}
    return {
        "data_sha256": file_hash(data_path),
        "provenance": provenance,
        "splits": split_metadata,
        "discretization": {
            "price_edges": discretizer.edges.tolist(),
            "volatility_threshold": discretizer.volatility_threshold,
            "momentum_neutral": discretizer.neutral,
        },
        "calibration": model_metadata,
        "selection": selection,
        "selection_rule": "Highest mean validation Sharpe across fixed training seeds",
        "candidate_count": 6,
        "initial_capital_usd": 10000,
        "execution": "Close signal; next adjusted open execution; following open valuation",
        "terminal_inventory": "Marked to market; not liquidated",
    }, snapshots


def run_experiments(output="tmp/inventory-run", data_path=None, steps=350000, seeds=(0, 1, 2)):
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output is occupied; choose a new directory to preserve recorded results")
    output.mkdir(parents=True, exist_ok=True)
    config = TrainingConfig(steps=steps)
    settings = {
        "training": asdict(config),
        "seeds": list(seeds),
        "state_space": asdict(StateSpace()),
        "synthetic": asdict(SyntheticConfig()),
    }
    snapshots = {}
    settings["synthetic_results"], synthetic_snapshots = synthetic_experiment(output, config, seeds)
    snapshots.update(synthetic_snapshots)
    if data_path:
        settings["historical_results"], historical_snapshots = historical_experiment(
            data_path, output, config, seeds
        )
        snapshots.update(historical_snapshots)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    settings["implementation_revision"] = (
        revision.stdout.strip() if revision.returncode == 0 else None
    )
    np.savez_compressed(output / "models.npz", **snapshots)
    (output / "run_manifest.json").write_text(
        json.dumps(settings, indent=2, allow_nan=False) + "\n"
    )
    return settings

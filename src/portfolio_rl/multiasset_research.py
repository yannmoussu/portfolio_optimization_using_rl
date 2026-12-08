import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from portfolio_rl.data import file_hash, load_prices
from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import MarketPanel, PortfolioCosts, align_prices
from portfolio_rl.multiasset_deep import EnsemblePolicy, load_policy, train_policy


def prepare_fold(panel, window, lookback):
    train_end, start, end = (pd.Timestamp(window[name]) for name in ("train_end", "start", "end"))
    if not train_end < start < end:
        raise ValueError("Training must end before a nonempty evaluation window")
    train_count = int(panel.dates.searchsorted(train_end, side="right"))
    end_count = int(panel.dates.searchsorted(end, side="right"))
    signal_start = int(panel.dates.searchsorted(start))
    if signal_start < lookback or end_count - signal_start < 3 or train_count < lookback + 3:
        raise ValueError("Insufficient training, evaluation, or warmup sessions")
    training = MarketPanel(
        panel.assets,
        panel.dates[:train_count],
        panel.opens[:train_count],
        panel.closes[:train_count],
    )
    evaluation = MarketPanel(
        panel.assets, panel.dates[:end_count], panel.opens[:end_count], panel.closes[:end_count]
    )
    return training, evaluation, signal_start, end_count - 3


def rollout(environment, policy, start, end):
    observation, _ = environment.reset(start, end)
    while True:
        observation, _, terminal, _, _ = environment.step(policy(observation))
        if terminal:
            return environment.history


def reference_policy(environment, name):
    previous_month = None

    def choose(observation):
        nonlocal previous_month
        month = environment.panel.dates[environment.index + 1].to_period("M")
        entry = previous_month is None
        rebalance = name == "equal_weight_monthly" and previous_month != month
        previous_month = month
        if name == "cash":
            return environment.actions.index("cash")
        if entry or rebalance:
            action = (
                "equal_weight" if name == "equal_weight_monthly" else name.removesuffix("_buy_hold")
            )
            return environment.actions.index(action)
        return environment.actions.index("hold")

    return choose


def path_metrics(history, capital):
    wealth = np.r_[capital, history.equity.to_numpy()]
    returns = np.diff(wealth) / wealth[:-1]
    volatility = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    result = {
        "observations": len(history),
        "total_return": float(wealth[-1] / capital - 1),
        "net_log_growth": float(np.log(wealth[-1] / capital)),
        "net_pnl": float(wealth[-1] - capital),
        "costs": float(history.cost.sum()),
        "turnover": float(history.turnover_fraction.sum()),
        "max_drawdown": float(np.min(wealth / np.maximum.accumulate(wealth) - 1)),
        "sharpe": float(np.mean(returns) / volatility * np.sqrt(252)) if volatility else 0.0,
        "reward_sum_bps": float(history.reward.sum()),
    }
    for column in history.columns:
        if column.startswith("value_"):
            result[f"mean_weight_{column.removeprefix('value_')}"] = float(
                (history[column] / history.equity).mean()
            )
    result["mean_weight_cash"] = float((history.cash / history.equity).mean())
    return result


def summarize(metrics, protocol):
    expected = {
        (window["name"], strategy, seed)
        for window in protocol["windows"]
        for strategy, seed in (
            *((name, -1) for name in protocol["references"]),
            *(("double_dqn", seed) for seed in protocol["seeds"]),
            ("ensemble", -1),
        )
    }
    actual = set(metrics[["window", "strategy", "seed"]].itertuples(index=False, name=None))
    if actual != expected or len(metrics) != len(expected):
        raise ValueError("Every registered window, seed, ensemble, and reference must appear once")
    if not np.isfinite(metrics[["net_log_growth", "observations"]]).all().all():
        raise ValueError("Evaluation results must be finite")
    baseline = metrics.loc[metrics.strategy == "SPY_buy_hold"].set_index("window").net_log_growth
    metrics = metrics.copy()
    metrics["excess_log_growth_vs_spy"] = metrics.net_log_growth - metrics.window.map(baseline)
    summary = metrics.groupby(["strategy", "seed"], as_index=False).agg(
        summed_net_log_growth=("net_log_growth", "sum"),
        summed_excess_log_growth_vs_spy=("excess_log_growth_vs_spy", "sum"),
        positive_windows_vs_spy=(
            "excess_log_growth_vs_spy",
            lambda values: int((values > 0).sum()),
        ),
        observations=("observations", "sum"),
        mean_window_turnover=("turnover", "mean"),
        mean_window_costs=("costs", "mean"),
    )
    summary["annualized_relative_growth_vs_spy"] = np.expm1(
        summary.summed_excess_log_growth_vs_spy * 252 / summary.observations
    )
    ensemble = summary.loc[summary.strategy == "ensemble"].iloc[0]
    seeds = summary.loc[summary.strategy == "double_dqn"]
    references = summary.loc[summary.strategy.isin(protocol["references"])]
    screen = protocol["promotion"]
    gates = {
        "positive_aggregate_excess_vs_spy": bool(ensemble.summed_excess_log_growth_vs_spy > 0),
        "enough_positive_windows_vs_spy": bool(
            ensemble.positive_windows_vs_spy >= screen["minimum_positive_windows_vs_spy"]
        ),
        "each_seed_positive_aggregate_excess_vs_spy": bool(
            len(seeds) == len(protocol["seeds"])
            and (seeds.summed_excess_log_growth_vs_spy > 0).all()
        ),
        "beats_each_passive_reference_in_aggregate": bool(
            len(references) == len(protocol["references"])
            and ensemble.summed_net_log_growth > references.summed_net_log_growth.max()
        ),
    }
    decision = {
        "candidate": protocol["name"],
        "eligible_for_development_promotion": all(gates.values()),
        "gates": gates,
        "evaluation_status": protocol["evaluation_status"],
        "independent_outperformance_established": False,
        "hyperparameters_changed_after_evaluation": False,
    }
    return metrics, summary, decision


def run_experiment(protocol_path):
    protocol_path = Path(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    for name, price_path in protocol["assets"].items():
        if file_hash(price_path) != protocol["input_sha256"][name]:
            raise ValueError(f"Input checksum differs from the registered {name} data")
    panel = align_prices(
        {name: load_prices(price_path) for name, price_path in protocol["assets"].items()},
        end=protocol["data_end"],
    )
    source_files = (
        "data.py",
        "environment.py",
        "multiasset.py",
        "multiasset_deep.py",
        "multiasset_research.py",
    )
    identity = {
        "protocol_sha256": file_hash(protocol_path),
        "source_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in source_files},
        "input_sha256": protocol["input_sha256"],
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    experiment_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = Path(protocol["output"])
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["experiment_id"] != experiment_id:
            raise ValueError(
                "Existing results belong to a different protocol, implementation, or data"
            )
        if (output / "decision.json").exists():
            print((output / "decision.json").read_text(), flush=True)
            return
    else:
        manifest = {
            **identity,
            "experiment_id": experiment_id,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "implementation_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "protocol": protocol,
            "checkpoints": "Local only under tmp/multiasset_dqn; state hashes recorded per fit",
            "risk_valuation": "Close-to-close within each window; terminal mark at final open",
            "aggregation": (
                "Sum of window log growth; windows reset independently to cash, "
                "not a continuous live portfolio"
            ),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    checkpoint_dir = Path("tmp/multiasset_dqn") / experiment_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (output / "paths").mkdir(exist_ok=True)
    (output / "learning_curves").mkdir(exist_ok=True)
    rows, fits = [], []
    for window in protocol["windows"]:
        training, evaluation, start, end = prepare_fold(panel, window, protocol["lookback"])

        def make_environment(market):
            return MultiAssetEnvironment(
                market,
                PortfolioCosts(**protocol["costs"]),
                protocol["initial_capital"],
                protocol["lookback"],
                protocol["benchmark"],
            )

        environment = make_environment(evaluation)
        policies = []

        def record(strategy, seed, policy):
            history = rollout(environment, policy, start, end)
            path = output / "paths" / f"{window['name']}_{strategy}_{seed}.csv"
            history.to_csv(path, index=False, float_format="%.10f")
            rows.append(
                {
                    "window": window["name"],
                    "strategy": strategy,
                    "seed": seed,
                    "first_signal": str(history.signal_date.iloc[0].date()),
                    "last_valuation": str(history.valuation_date.iloc[-1].date()),
                    **path_metrics(history, protocol["initial_capital"]),
                }
            )

        for reference in protocol["references"]:
            record(reference, -1, reference_policy(environment, reference))
        for seed in protocol["seeds"]:
            label = f"{window['name']}_seed_{seed}"
            checkpoint = checkpoint_dir / f"{label}.pt"
            training_environment = make_environment(training)
            if checkpoint.exists():
                details = json.loads(checkpoint.with_suffix(".json").read_text())
                if details.get("checkpoint_sha256") != file_hash(checkpoint):
                    raise ValueError("Cached checkpoint is incomplete or its checksum differs")
                policy = load_policy(checkpoint, training_environment)
            else:
                print(f"Training {label}", flush=True)
                policy, details = train_policy(
                    training_environment, protocol["training"], seed, checkpoint
                )
                details["checkpoint_sha256"] = file_hash(checkpoint)
                checkpoint.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")
            policy.validate(environment)
            policies.append(policy)
            fits.append({"window": window["name"], **details})
            (output / "learning_curves" / f"{label}.csv").write_bytes(
                checkpoint.with_suffix(".csv").read_bytes()
            )
            record("double_dqn", seed, policy)
            print(f"Finished {label}: net return {100 * rows[-1]['total_return']:.2f}%", flush=True)
        record("ensemble", -1, EnsemblePolicy(policies))
        print(
            f"Ensemble {window['name']}: net return {100 * rows[-1]['total_return']:.2f}%",
            flush=True,
        )
    metrics, summary, decision = summarize(pd.DataFrame(rows), protocol)
    metrics.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    (output / "training_details.json").write_text(json.dumps(fits, indent=2) + "\n")
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run one registered multi-asset Double DQN experiment"
    )
    parser.add_argument("--protocol", default="experiments/multiasset_double_dqn.json")
    args = parser.parse_args()
    run_experiment(args.protocol)


if __name__ == "__main__":
    main()

import argparse
import json
import platform
import shutil
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_rl.allocation import (
    AllocationCosts,
    TabularAllocationPolicy,
    allocation_backtest,
    allocation_heuristics,
    allocation_metrics,
    allocation_model,
)
from portfolio_rl.balanced import train_balanced
from portfolio_rl.data import file_hash, load_prices
from portfolio_rl.features import allocation_dataset, chronological_window, fit_market_states
from portfolio_rl.mdp import StateSpace, synthetic_model, value_iteration


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def median_policy(policies):
    return lambda row, weight: float(np.median([policy(row, weight) for policy in policies]))


def input_identity(protocol_path, data_path, protocol):
    identity = {"protocol_sha256": file_hash(protocol_path), "data_sha256": file_hash(data_path)}
    if protocol.get("auxiliary_data"):
        identity["auxiliary_sha256"] = {
            name: file_hash(path) for name, path in protocol["auxiliary_data"].items()
        }
    return identity


def reuse_compatible_validation(protocol, data_path, output):
    reuse = protocol.get("reuse_validation")
    if not reuse:
        return
    original = json.loads(Path(reuse["protocol"]).read_text())
    for key, value in original.items():
        if key != "candidate_families" and protocol.get(key) != value:
            raise ValueError(f"Cannot reuse validation after changing {key}")
    source = Path(reuse["directory"])
    expected = input_identity(reuse["protocol"], data_path, original)
    if json.loads((source / "identity.json").read_text()) != expected:
        raise ValueError("Reused validation has incompatible provenance")
    for path in source.glob("validation_fold*.json"):
        destination = output / path.name
        if not destination.exists():
            shutil.copyfile(path, destination)


def fit_policy(family, seed, training, space, model, protocol, costs, artifact):
    if family in allocation_heuristics():
        return allocation_heuristics()[family], {"elapsed_seconds": 0}
    if family.endswith("dqn"):
        from portfolio_rl.deep import train_double_dqn

        counts = {"SPY": len(training)}
        pooled = [training]
        if family == "pooled_double_dqn":
            for name, path in protocol["auxiliary_data"].items():
                auxiliary = allocation_dataset(load_prices(path))
                auxiliary = auxiliary.loc[
                    (auxiliary.index >= training.index.min())
                    & (auxiliary.exit_date <= training.exit_date.max())
                ]
                pooled.append(auxiliary)
                counts[name] = len(auxiliary)
        parameters = {**protocol["dqn"], **protocol.get("dqn_variants", {}).get(family, {})}
        policy, information = train_double_dqn(
            pd.concat(pooled), space.actions, costs, seed, parameters, artifact.with_suffix(".pt")
        )
        information["training_rows_by_asset"] = counts
        return policy, information
    if family == "exact":
        started = time.perf_counter()
        policy, _, _ = value_iteration(model)
        np.savez_compressed(artifact, policy=policy)
        return TabularAllocationPolicy(policy, space), {
            "elapsed_seconds": time.perf_counter() - started,
            "training_model_J": float(model.evaluate(policy)[: space.market_states].mean()),
        }
    fitted = train_balanced(
        model,
        family,
        seed,
        steps=protocol["tabular"]["steps"],
        exponent=protocol["tabular"]["learning_exponent"],
    )
    np.savez_compressed(
        artifact,
        q_values=fitted["q_values"],
        visits=fitted["visits"],
        trace=fitted["trace"],
        policy=fitted["policy"],
    )
    return TabularAllocationPolicy(fitted["policy"], space), {
        "elapsed_seconds": fitted["elapsed_seconds"],
        "minimum_visits": int(fitted["visits"].min()),
        "coverage": float((fitted["visits"] > 0).mean()),
        "training_model_J": float(model.evaluate(fitted["policy"])[: space.market_states].mean()),
    }


def setup_window(dataset, start, end, protocol):
    space = StateSpace(
        inventory_cap=len(protocol["allocations"]) - 1, price_bins=protocol["tabular"]["price_bins"]
    )
    training, evaluation = chronological_window(
        dataset, start, end, protocol["training_window_years"]
    )
    encoded, discretizer = fit_market_states(training, dataset, space)
    training = encoded.loc[training.index]
    evaluation = encoded.loc[evaluation.index]
    costs = AllocationCosts(
        proportional=protocol["one_way_cost_bps"] / 10000,
        quadratic=protocol["quadratic_cost_fraction"],
        band=protocol["rebalance_band"],
    )
    model, metadata = allocation_model(training, space, costs, protocol["tabular"]["gamma"])
    optimal, _, _ = value_iteration(model)
    metadata.update(
        {
            "price_edges": discretizer.edges.tolist(),
            "volatility_threshold": discretizer.volatility_threshold,
            "training_first_decision": str(training.index[0].date()),
            "training_last_exit": str(training.exit_date.iloc[-1].date()),
            "training_observations": len(training),
            "evaluation_first_decision": str(evaluation.index[0].date()),
            "evaluation_last_exit": str(evaluation.exit_date.iloc[-1].date()),
            "optimal_training_model_J": float(
                model.evaluate(optimal)[: space.market_states].mean()
            ),
        }
    )
    return training, evaluation, space, costs, model, metadata


def validate(protocol_path, data_path, output, families=None):
    started = time.perf_counter()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    protocol = json.loads(Path(protocol_path).read_text())
    families = families or protocol["candidate_families"]
    if not set(families) <= set(protocol["candidate_families"]):
        raise ValueError("Every candidate must be registered before validation")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = output / "models"
    artifacts.mkdir(exist_ok=True)
    identity = input_identity(protocol_path, data_path, protocol)
    identity_path = output / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Output belongs to a different dataset or protocol")
    write_json(identity_path, identity)
    reuse_compatible_validation(protocol, data_path, output)
    dataset = allocation_dataset(load_prices(data_path))
    windows = []
    for fold, (start, end) in enumerate(protocol["validation_windows"]):
        training, evaluation, space, costs, model, metadata = setup_window(
            dataset, start, end, protocol
        )
        windows.append({"fold": fold, **metadata})
        for family in families:
            result_path = output / f"validation_fold{fold}_{family}.json"
            if result_path.exists():
                continue
            stochastic = family in {"q_learning", "sarsa"} or family.endswith("dqn")
            seeds = protocol["seeds"] if stochastic else [-1]
            policies, records = [], []
            for seed in seeds:
                print(f"Validation {start[:4]}-{end[:4]}: {family}, seed {seed}", flush=True)
                artifact = artifacts / f"fold{fold}_{family}_{seed}.npz"
                policy, information = fit_policy(
                    family, seed, training, space, model, protocol, costs, artifact
                )
                policies.append(policy)
                path = allocation_backtest(evaluation, policy, costs, protocol["initial_capital"])
                records.append(
                    {
                        "fold": fold,
                        "family": family,
                        "seed": seed,
                        **allocation_metrics(path, protocol["initial_capital"]),
                        **information,
                    }
                )
            if stochastic:
                path = allocation_backtest(
                    evaluation, median_policy(policies), costs, protocol["initial_capital"]
                )
                records.append(
                    {
                        "fold": fold,
                        "family": family,
                        "seed": -2,
                        **allocation_metrics(path, protocol["initial_capital"]),
                    }
                )
            write_json(result_path, records)
    write_json(output / "windows.json", windows)
    all_records = []
    for path in sorted(output.glob("validation_fold*.json")):
        all_records.extend(json.loads(path.read_text()))
    frame = pd.DataFrame(all_records)
    frame.to_csv(output / "validation_metrics.csv", index=False)
    deployed = frame.loc[frame.seed < 0]
    summary = deployed.groupby("family").agg(
        log_return=("log_return", "sum"),
        observations=("observations", "sum"),
        fold_count=("fold", "nunique"),
        mean_turnover=("turnover", "mean"),
        mean_exposure=("mean_exposure", "mean"),
    )
    if "buy_hold" in summary.index:
        summary["excess_log_return"] = summary.log_return - summary.loc["buy_hold", "log_return"]
        summary["annualized_excess_growth"] = np.expm1(
            summary.excess_log_return * 252 / summary.observations
        )
    summary.sort_values("log_return", ascending=False).to_csv(output / "validation_summary.csv")
    write_json(
        output / "validation_run.json",
        {
            **identity,
            "implementation_revision": revision,
            "families": families,
            "elapsed_seconds": time.perf_counter() - started,
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
        },
    )
    return summary


def finalize(protocol_path, data_path, output):
    protocol = json.loads(Path(protocol_path).read_text())
    output = Path(output)
    identity = input_identity(protocol_path, data_path, protocol)
    if json.loads((output / "identity.json").read_text()) != identity:
        raise ValueError("Validation provenance mismatch")
    selection_path = output / "selection.json"
    if (output / "holdout_metrics.csv").exists():
        raise ValueError("Holdout has already been evaluated; keep the frozen result")
    summary = pd.read_csv(output / "validation_summary.csv", index_col="family")
    if set(summary.index) != set(protocol["candidate_families"]):
        raise ValueError("Complete every registered family before opening the holdout")
    if (summary.fold_count != len(protocol["validation_windows"])).any():
        raise ValueError("Every candidate must complete every validation fold")
    ranking = summary.loc[protocol["candidate_families"]].sort_values(
        "log_return", ascending=False, kind="stable"
    )
    winner = str(ranking.index[0])
    selection = {
        "winner": winner,
        "criterion": protocol["selection_rule"],
        "validation_excess_log_return": float(ranking.iloc[0].excess_log_return),
        "holdout_used_for_selection": False,
        **identity,
    }
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("The previously frozen selection cannot be changed")
    write_json(selection_path, selection)
    print(f"Frozen winner before holdout evaluation: {winner}", flush=True)
    dataset = allocation_dataset(load_prices(data_path))
    training, evaluation, space, costs, model, metadata = setup_window(
        dataset, *protocol["holdout"], protocol
    )
    stochastic = winner in {"q_learning", "sarsa"} or winner.endswith("dqn")
    seeds = protocol["seeds"] if stochastic else [-1]
    fitted = []
    for seed in seeds:
        policy, _ = fit_policy(
            winner,
            seed,
            training,
            space,
            model,
            protocol,
            costs,
            output / "models" / f"final_{winner}_{seed}.npz",
        )
        fitted.append(policy)
    policies = {"selected": median_policy(fitted), "buy_hold": allocation_heuristics()["buy_hold"]}
    results = []
    for name, policy in policies.items():
        path = allocation_backtest(evaluation, policy, costs, protocol["initial_capital"])
        path.to_csv(output / f"holdout_{name}.csv", float_format="%.10f")
        results.append(
            {
                "strategy": name,
                "family": winner if name == "selected" else "buy_hold",
                **allocation_metrics(path, protocol["initial_capital"]),
            }
        )
    metrics = pd.DataFrame(results)
    metrics.to_csv(output / "holdout_metrics.csv", index=False)
    stress = []
    for bps in protocol["robustness"]["one_way_cost_bps"]:
        for name, policy in policies.items():
            path = allocation_backtest(
                evaluation,
                policy,
                replace(costs, proportional=bps / 10000),
                protocol["initial_capital"],
            )
            stress.append(
                {
                    "strategy": name,
                    "cost_bps": bps,
                    **allocation_metrics(path, protocol["initial_capital"]),
                }
            )
    pd.DataFrame(stress).to_csv(output / "holdout_cost_sensitivity.csv", index=False)
    write_json(output / "holdout_window.json", {**metadata, "costs": asdict(costs)})
    return metrics


def convergence(output, steps=1000000):
    model = synthetic_model()
    exact, _, _ = value_iteration(model)
    optimum = float(model.evaluate(exact)[: model.space.market_states].mean())
    rows = []
    for algorithm in ("q_learning", "sarsa"):
        for seed in (0, 1, 2):
            learned = train_balanced(model, algorithm, seed, steps=steps)
            value = float(model.evaluate(learned["policy"])[: model.space.market_states].mean())
            rows.append(
                {
                    "algorithm": algorithm,
                    "seed": seed,
                    "steps": steps,
                    "discounted_reward": value,
                    "optimal_reward": optimum,
                    "optimality_gap": optimum - value,
                    "minimum_visits": int(learned["visits"].min()),
                    "elapsed_seconds": learned["elapsed_seconds"],
                }
            )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Registered net-return allocation research")
    parser.add_argument("stage", choices=["validate", "finalize", "convergence"])
    parser.add_argument("--protocol", default="experiments/protocol_v2.json")
    parser.add_argument("--data", default="data/spy_extended.csv")
    parser.add_argument("--output", default="results/v2")
    parser.add_argument("--families", nargs="+")
    args = parser.parse_args(argv)
    if args.stage == "validate":
        validate(args.protocol, args.data, args.output, args.families)
    elif args.stage == "finalize":
        finalize(args.protocol, args.data, args.output)
    else:
        convergence(Path(args.output) / "synthetic_convergence.csv")


if __name__ == "__main__":
    main()

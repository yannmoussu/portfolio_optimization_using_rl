import argparse
import io
import json
import platform
import shutil
import subprocess
import time
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError, version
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


def training_identity(data_path, protocol):
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scipy", "torch"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    configuration = {
        key: value
        for key, value in protocol.items()
        if key not in {"candidate_families", "reuse_validation"}
    }
    files = (
        "allocation.py",
        "backtest.py",
        "balanced.py",
        "data.py",
        "deep.py",
        "features.py",
        "learning.py",
        "mdp.py",
        "research.py",
    )
    identity = {
        "configuration": configuration,
        "data_sha256": file_hash(data_path),
        "source_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in files},
        "versions": versions,
    }
    if protocol.get("auxiliary_data"):
        identity["auxiliary_sha256"] = {
            name: file_hash(path) for name, path in protocol["auxiliary_data"].items()
        }
    return identity


def check_cached_fold(path, expected):
    metadata_path = path.parent / "provenance" / path.name
    if not metadata_path.exists():
        raise ValueError("Cached fold has unknown training provenance; use a new output directory")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("training_identity") != expected:
        raise ValueError("Cached fold has an incompatible training implementation or environment")
    if metadata.get("records_sha256") != file_hash(path):
        raise ValueError("Cached fold records differ from their training provenance")
    for relative, digest in metadata.get("artifacts_sha256", {}).items():
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("Cached model path must remain inside its output directory")
        artifact = path.parent / relative
        if not artifact.is_file() or file_hash(artifact) != digest:
            raise ValueError("Cached model differs from its training provenance")
    return metadata


def archived_validation_summary(output, protocol, identity):
    expected = {
        f"validation_fold{fold}_{family}.json"
        for fold in range(len(protocol["validation_windows"]))
        for family in protocol["candidate_families"]
    }
    actual = {path.name for path in output.glob("validation_fold*.json")}
    required = ("validation_summary.csv", "validation_metrics.csv", "validation_run.json")
    if actual != expected or not all((output / name).is_file() for name in required):
        raise ValueError("Legacy validation is incomplete; use a new output directory")
    manifest = json.loads((output / "validation_run.json").read_text())
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError("Archived validation provenance differs from its protocol or data")
    summary = pd.read_csv(output / "validation_summary.csv", index_col="family")
    if (
        set(summary.index) != set(protocol["candidate_families"])
        or (summary.fold_count != len(protocol["validation_windows"])).any()
    ):
        raise ValueError("Legacy validation is incomplete; use a new output directory")
    print(
        "Displaying complete archived validation without changes; "
        "per-fit training implementation provenance is unknown.",
        flush=True,
    )
    return summary


def aggregate_validation(frame):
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
    return summary


def checked_validation_summary(output, protocol, fitted_identity):
    expected_files = {
        f"validation_fold{fold}_{family}.json"
        for fold in range(len(protocol["validation_windows"]))
        for family in protocol["candidate_families"]
    }
    files = sorted(output.glob("validation_fold*.json"))
    if {path.name for path in files} != expected_files:
        raise ValueError("Complete every registered family and fold before opening the holdout")
    records = []
    for path in files:
        check_cached_fold(path, fitted_identity)
        records.extend(json.loads(path.read_text()))
    frame = pd.DataFrame(records)
    expected_records = {
        (fold, family, seed)
        for fold in range(len(protocol["validation_windows"]))
        for family in protocol["candidate_families"]
        for seed in (
            [*protocol["seeds"], -2]
            if family in {"q_learning", "sarsa"} or family.endswith("dqn")
            else [-1]
        )
    }
    keys = ["fold", "family", "seed"]
    if (
        not set(keys).issubset(frame.columns)
        or set(frame[keys].itertuples(index=False, name=None)) != expected_records
        or len(frame) != len(expected_records)
    ):
        raise ValueError("Validation records do not cover every declared fold, family and seed")
    manifest = json.loads((output / "validation_run.json").read_text())
    fingerprints = manifest.get("aggregation_sha256", {})
    for name in ("validation_metrics.csv", "validation_summary.csv"):
        path = output / name
        if not path.is_file() or fingerprints.get(name) != file_hash(path):
            raise ValueError("Validation aggregation differs from its recorded provenance")
    saved_metrics = pd.read_csv(output / "validation_metrics.csv")
    expected_metrics = pd.read_csv(io.StringIO(frame.to_csv(index=False)))
    summary = aggregate_validation(frame)
    saved_summary = pd.read_csv(output / "validation_summary.csv", index_col="family")
    if set(saved_metrics.columns) != set(frame.columns):
        raise ValueError("Validation aggregation is inconsistent with its verified folds")
    try:
        pd.testing.assert_frame_equal(
            saved_metrics[frame.columns].sort_values(keys).reset_index(drop=True),
            expected_metrics.sort_values(keys).reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            rtol=1e-10,
            atol=1e-12,
        )
        pd.testing.assert_frame_equal(
            saved_summary.sort_index(),
            summary.sort_index(),
            check_dtype=False,
            check_exact=False,
            rtol=1e-10,
            atol=1e-12,
        )
    except AssertionError as error:
        raise ValueError(
            "Validation aggregation is inconsistent with its verified folds"
        ) from error
    return summary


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
    context_path = source / "validation_provenance.json"
    if not context_path.exists():
        raise ValueError("Reused validation has unknown training provenance; use a new protocol")
    context = json.loads(context_path.read_text())
    expected_training = training_identity(data_path, protocol)
    if context.get("inputs") != expected or context.get("training_identity") != expected_training:
        raise ValueError("Reused validation has an incompatible training implementation")
    cached = [
        (path, check_cached_fold(path, expected_training))
        for path in source.glob("validation_fold*.json")
    ]
    for path, metadata in cached:
        destination = output / path.name
        if not destination.exists():
            shutil.copyfile(path, destination)
            shutil.copyfile(source / "provenance" / path.name, output / "provenance" / path.name)
            for relative in metadata.get("artifacts_sha256", {}):
                target = output / relative
                if target.exists() and file_hash(target) != metadata["artifacts_sha256"][relative]:
                    raise ValueError("Reused model would replace an incompatible artifact")
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source / relative, target)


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
    protocol = json.loads(Path(protocol_path).read_text())
    families = families or protocol["candidate_families"]
    if not set(families) <= set(protocol["candidate_families"]):
        raise ValueError("Every candidate must be registered before validation")
    output = Path(output)
    if output.exists() and not output.is_dir():
        raise ValueError("Output is occupied; choose a new directory")
    identity = input_identity(protocol_path, data_path, protocol)
    identity_path = output / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Output belongs to a different dataset or protocol")
    context_path = output / "validation_provenance.json"
    existing = sorted(output.glob("validation_fold*.json"))
    registered = {
        f"validation_fold{fold}_{family}.json"
        for fold in range(len(protocol["validation_windows"]))
        for family in protocol["candidate_families"]
    }
    if any(path.name not in registered for path in existing):
        raise ValueError("Output contains unregistered cached folds; use a new directory")
    if identity_path.exists() and not context_path.exists() and not existing:
        raise ValueError("Legacy validation is incomplete; use a new output directory")
    if existing and not context_path.exists():
        if not identity_path.exists():
            raise ValueError("Legacy validation has unknown identity; use a new output directory")
        return archived_validation_summary(output, protocol, identity)
    if output.exists() and any(output.iterdir()) and not identity_path.exists():
        raise ValueError("Output is occupied; choose a new directory")
    fitted_identity = training_identity(data_path, protocol)
    context = {"schema_version": 1, "inputs": identity, "training_identity": fitted_identity}
    if context_path.exists() and json.loads(context_path.read_text()) != context:
        raise ValueError("Validation has an incompatible training implementation or environment")
    for path in existing:
        check_cached_fold(path, fitted_identity)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    output.mkdir(parents=True, exist_ok=True)
    artifacts = output / "models"
    artifacts.mkdir(exist_ok=True)
    (output / "provenance").mkdir(exist_ok=True)
    write_json(identity_path, identity)
    if not context_path.exists():
        write_json(context_path, context)
    reuse_compatible_validation(protocol, data_path, output)
    dataset = allocation_dataset(load_prices(data_path))
    windows, new_folds = [], []
    for fold, (start, end) in enumerate(protocol["validation_windows"]):
        training, evaluation, space, costs, model, metadata = setup_window(
            dataset, start, end, protocol
        )
        windows.append({"fold": fold, **metadata})
        for family in families:
            result_path = output / f"validation_fold{fold}_{family}.json"
            if result_path.exists():
                check_cached_fold(result_path, fitted_identity)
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
            model_files = sorted(artifacts.glob(f"fold{fold}_{family}_*.*"))
            write_json(
                output / "provenance" / result_path.name,
                {
                    "training_identity": fitted_identity,
                    "training_revision": revision,
                    "training_protocol_sha256": identity["protocol_sha256"],
                    "records_sha256": file_hash(result_path),
                    "artifacts_sha256": {
                        str(path.relative_to(output)): file_hash(path) for path in model_files
                    },
                },
            )
            new_folds.append(result_path.name)
    write_json(output / "windows.json", windows)
    all_records = []
    for path in sorted(output.glob("validation_fold*.json")):
        check_cached_fold(path, fitted_identity)
        all_records.extend(json.loads(path.read_text()))
    frame = pd.DataFrame(all_records)
    frame.to_csv(output / "validation_metrics.csv", index=False)
    summary = aggregate_validation(frame)
    summary.sort_values("log_return", ascending=False).to_csv(output / "validation_summary.csv")
    write_json(
        output / "validation_run.json",
        {
            **identity,
            "aggregation_revision": revision,
            "aggregation_sha256": {
                name: file_hash(output / name)
                for name in ("validation_metrics.csv", "validation_summary.csv")
            },
            "training_provenance": "Per-fit identities are retained under provenance/",
            "new_folds": new_folds,
            "reused_folds": sorted(
                path.name
                for path in output.glob("validation_fold*.json")
                if path.name not in new_folds
            ),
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
    context_path = output / "validation_provenance.json"
    fitted_identity = training_identity(data_path, protocol)
    if not context_path.exists():
        raise ValueError("Legacy training provenance is unknown; use a new output directory")
    context = json.loads(context_path.read_text())
    if context.get("inputs") != identity or context.get("training_identity") != fitted_identity:
        raise ValueError("Validation has an incompatible training implementation or environment")
    summary = checked_validation_summary(output, protocol, fitted_identity)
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

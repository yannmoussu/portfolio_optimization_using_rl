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
from portfolio_rl.multiasset import PortfolioCosts, align_prices
from portfolio_rl.multiasset_cadence import (
    CadencedPolicy,
    validate_frozen_models,
    verify_daily_control,
)
from portfolio_rl.multiasset_counterfactual import train_counterfactual_policy
from portfolio_rl.multiasset_deep import EnsemblePolicy, load_policy
from portfolio_rl.multiasset_research import path_metrics, prepare_fold, rollout, summarize


def compare_counterfactual_training(metrics, baseline):
    keys = ["window", "strategy", "seed"]
    columns = ["total_return", "net_log_growth", "costs", "turnover"]
    candidate = metrics.loc[metrics.strategy.isin(["double_dqn", "ensemble"])]
    previous = baseline.loc[baseline.strategy.isin(["double_dqn", "ensemble"])]
    compared = candidate[keys + columns].merge(
        previous[keys + columns],
        on=keys,
        how="outer",
        indicator=True,
        suffixes=("_counterfactual", "_reference"),
        validate="one_to_one",
    )
    if not (compared._merge == "both").all():
        raise ValueError("Every counterfactual seed and ensemble requires a matching reference")
    compared = compared.drop(columns="_merge")
    for column in columns:
        compared[f"{column}_difference"] = (
            compared[f"{column}_counterfactual"] - compared[f"{column}_reference"]
        )
    return compared


def verify_counterfactual_artifacts(output, protocol):
    output = Path(output)
    fits = json.loads((output / "training_details.json").read_text())
    expected = {
        (window["name"], seed) for window in protocol["windows"] for seed in protocol["seeds"]
    }
    if len(fits) != len(expected) or {(fit["window"], fit["seed"]) for fit in fits} != expected:
        raise ValueError("Every registered counterfactual fit must be retained")
    parameters = protocol["training"]
    interactions = parameters["learning_starts"] + parameters["train_interval"] * (
        parameters["updates"] - 1
    )
    actions = len(protocol["assets"]) + 3
    for fit in fits:
        checkpoint = output / "models" / f"{fit['window']}_seed_{fit['seed']}.pt"
        if file_hash(checkpoint) != fit["checkpoint_sha256"]:
            raise ValueError("Completed counterfactual checkpoint checksum differs")
        if json.loads(checkpoint.with_suffix(".json").read_text()) != {
            key: value for key, value in fit.items() if key != "window"
        }:
            raise ValueError("Completed counterfactual diagnostics differ")
        if not fit["behavior_fork_equality_verified"] or (
            fit["updates"] != parameters["updates"]
            or fit["interactions"] != interactions
            or fit["counterfactual_transitions"] != interactions * actions
            or fit["optimizer_target_pairs"]
            != parameters["updates"] * parameters["batch_size"] * actions
        ):
            raise ValueError("Completed counterfactual fit differs from its fixed budget")


def run_experiment(protocol_path):
    protocol_path = Path(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    if (
        protocol["training_update"] != "all_action_double_dqn"
        or protocol["training_reward_multiplier"] != 1.0
    ):
        raise ValueError("This experiment fixes all-action learning with original reward units")
    baseline = Path(protocol["baseline_results"])
    inputs = {
        protocol["baseline_protocol"]: protocol["baseline_protocol_sha256"],
        protocol["baseline_training_protocol"]: protocol["baseline_training_protocol_sha256"],
        str(baseline / "manifest.json"): protocol["baseline_manifest_sha256"],
        str(baseline / "metrics.csv"): protocol["baseline_metrics_sha256"],
        **{path: protocol["input_sha256"][name] for name, path in protocol["assets"].items()},
    }
    for path, digest in inputs.items():
        if file_hash(path) != digest:
            raise ValueError(f"Registered counterfactual input differs: {path}")
    validate_frozen_models({**protocol, "frozen_models": protocol["baseline_frozen_models"]})
    original = json.loads((baseline / "manifest.json").read_text())
    training_protocol = json.loads(Path(protocol["baseline_training_protocol"]).read_text())
    if protocol["training"] != training_protocol["training"]:
        raise ValueError("Optimizer and daily-equivalent schedule parameters must remain unchanged")
    for key in (
        "assets",
        "input_sha256",
        "data_end",
        "initial_capital",
        "benchmark",
        "lookback",
        "costs",
        "seeds",
        "windows",
        "references",
        "promotion",
        "decision_interval_sessions",
        "cadence_rule",
        "observation_rule",
    ):
        if protocol[key] != original["protocol"][key]:
            raise ValueError(f"Counterfactual training must preserve the baseline's {key}")
    for name, digest in original["source_sha256"].items():
        if file_hash(Path(__file__).with_name(name)) != digest:
            raise ValueError("The original five-session implementation must remain unchanged")
    sources = {
        **original["source_sha256"],
        **{
            name: file_hash(Path(__file__).with_name(name))
            for name in ("multiasset_counterfactual.py", "multiasset_counterfactual_research.py")
        },
    }
    identity = {
        "protocol_sha256": file_hash(protocol_path),
        "source_sha256": sources,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    experiment_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = Path(protocol["output"])
    if output.resolve() == baseline.resolve():
        raise ValueError("Counterfactual results cannot overwrite its frozen baseline")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())["experiment_id"] != experiment_id:
            raise ValueError("Existing counterfactual results belong to a different experiment")
        if (output / "decision.json").exists():
            verify_counterfactual_artifacts(output, protocol)
            print((output / "decision.json").read_text(), flush=True)
            return
    else:
        manifest_path.write_text(
            json.dumps(
                {
                    **identity,
                    "experiment_id": experiment_id,
                    "protocol": protocol,
                    "implementation_revision": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], text=True
                    ).strip(),
                    "started_at_utc": datetime.now(timezone.utc).isoformat(),
                    "training_performed": True,
                    "risk_valuation": original["risk_valuation"],
                    "aggregation": original["aggregation"],
                },
                indent=2,
            )
            + "\n"
        )
    torch.set_num_threads(1)
    panel = align_prices(
        {name: load_prices(path) for name, path in protocol["assets"].items()},
        end=protocol["data_end"],
    )
    contexts, controls = [], []
    for window in protocol["windows"]:
        training, evaluation, start, end = prepare_fold(panel, window, protocol["lookback"])
        environment = MultiAssetEnvironment(
            evaluation,
            PortfolioCosts(**protocol["costs"]),
            protocol["initial_capital"],
            protocol["lookback"],
            protocol["benchmark"],
        )
        policies = []
        for seed in protocol["seeds"]:
            checkpoint = next(
                item["path"]
                for item in protocol["baseline_frozen_models"]
                if item["window"] == window["name"] and item["seed"] == seed
            )
            policies.append(load_policy(checkpoint, environment))
        candidates = [
            *(
                ("double_dqn", seed, policy)
                for seed, policy in zip(protocol["seeds"], policies, strict=True)
            ),
            ("ensemble", -1, EnsemblePolicy(policies)),
        ]
        for strategy, seed, policy in candidates:
            history = rollout(
                environment,
                CadencedPolicy(policy, protocol["decision_interval_sessions"]),
                start,
                end,
            )
            expected = pd.read_csv(baseline / "paths" / f"{window['name']}_{strategy}_{seed}.csv")
            error = verify_daily_control(history, expected)
            controls.append(
                {
                    "window": window["name"],
                    "strategy": strategy,
                    "seed": seed,
                    "transitions": len(history),
                    "maximum_equity_difference": error,
                    "actions_reproduced": True,
                }
            )
        contexts.append((window, training, environment, start, end))
    pd.DataFrame(controls).to_csv(output / "controls.csv", index=False)
    print(f"Verified {len(controls)} frozen controls before fitting", flush=True)
    reference = pd.read_csv(baseline / "metrics.csv")
    rows = reference.loc[reference.strategy.isin(protocol["references"])].to_dict("records")
    fits = []
    (output / "models").mkdir(exist_ok=True)
    (output / "paths").mkdir(exist_ok=True)
    for window, training, environment, start, end in contexts:
        policies = []
        for seed in protocol["seeds"]:
            checkpoint = output / "models" / f"{window['name']}_seed_{seed}.pt"
            if checkpoint.exists():
                details = json.loads(checkpoint.with_suffix(".json").read_text())
                if details.get("checkpoint_sha256") != file_hash(checkpoint):
                    raise ValueError(
                        "Cached counterfactual model is incomplete or its checksum differs"
                    )
                policy = load_policy(checkpoint, environment)
            else:
                training_environment = MultiAssetEnvironment(
                    training,
                    PortfolioCosts(**protocol["costs"]),
                    protocol["initial_capital"],
                    protocol["lookback"],
                    protocol["benchmark"],
                )
                print(f"Training {window['name']} seed {seed}", flush=True)
                policy, details = train_counterfactual_policy(
                    training_environment,
                    protocol["training"],
                    seed,
                    checkpoint,
                )
                details["checkpoint_sha256"] = file_hash(checkpoint)
                checkpoint.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")
            policy.validate(environment)
            policies.append(policy)
            fits.append({"window": window["name"], **details})
            history = rollout(
                environment,
                CadencedPolicy(policy, protocol["decision_interval_sessions"]),
                start,
                end,
            )
            history.to_csv(
                output / "paths" / f"{window['name']}_double_dqn_{seed}.csv",
                index=False,
                float_format="%.10f",
            )
            rows.append(
                {
                    "window": window["name"],
                    "strategy": "double_dqn",
                    "seed": seed,
                    "first_signal": str(history.signal_date.iloc[0].date()),
                    "last_valuation": str(history.valuation_date.iloc[-1].date()),
                    **path_metrics(history, protocol["initial_capital"]),
                }
            )
            print(
                f"Finished {window['name']} seed {seed}: {100 * rows[-1]['total_return']:.2f}% net",
                flush=True,
            )
        history = rollout(
            environment,
            CadencedPolicy(EnsemblePolicy(policies), protocol["decision_interval_sessions"]),
            start,
            end,
        )
        history.to_csv(
            output / "paths" / f"{window['name']}_ensemble_-1.csv",
            index=False,
            float_format="%.10f",
        )
        rows.append(
            {
                "window": window["name"],
                "strategy": "ensemble",
                "seed": -1,
                "first_signal": str(history.signal_date.iloc[0].date()),
                "last_valuation": str(history.valuation_date.iloc[-1].date()),
                **path_metrics(history, protocol["initial_capital"]),
            }
        )
        print(f"Ensemble {window['name']}: {100 * rows[-1]['total_return']:.2f}% net", flush=True)
    metrics, summary, decision = summarize(pd.DataFrame(rows), protocol)
    compared = compare_counterfactual_training(metrics, reference)
    improved = bool(
        compared.loc[compared.strategy == "ensemble", "net_log_growth_difference"].sum() > 0
    )
    decision.update(
        {
            "training_performed": True,
            "baseline_controls_verified": len(controls),
            "improves_previous_ensemble_aggregate_growth": improved,
            "retained_candidate": bool(improved and decision["eligible_for_development_promotion"]),
            "training_settings_changed_after_evaluation": False,
        }
    )
    metrics.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    compared.to_csv(output / "comparison.csv", index=False)
    (output / "training_details.json").write_text(json.dumps(fits, indent=2) + "\n")
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Train one all-action counterfactual Double DQN candidate"
    )
    parser.add_argument("--protocol", default="experiments/multiasset_counterfactual.json")
    run_experiment(parser.parse_args().protocol)


if __name__ == "__main__":
    main()

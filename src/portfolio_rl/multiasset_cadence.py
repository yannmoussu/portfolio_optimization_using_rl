import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from portfolio_rl.data import file_hash, load_prices
from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import PortfolioCosts, align_prices
from portfolio_rl.multiasset_deep import EnsemblePolicy, load_policy
from portfolio_rl.multiasset_research import path_metrics, prepare_fold, rollout, summarize


class CadencedPolicy:
    def __init__(self, policy, interval, hold_action=0):
        if isinstance(interval, bool) or not isinstance(interval, Integral) or interval < 1:
            raise ValueError("Decision interval must be a positive integer number of sessions")
        self.policy, self.interval, self.hold_action = policy, int(interval), hold_action
        self.reset()

    def reset(self):
        self.signals = 0

    def __call__(self, observation):
        action = self.policy(observation) if self.signals % self.interval == 0 else self.hold_action
        self.signals += 1
        return action


def verify_daily_control(history, expected):
    if len(history) != len(expected):
        raise ValueError("Frozen daily control has a different number of transitions")
    for column in ("signal_date", "execution_date", "valuation_date", "valuation_price", "action"):
        if not np.array_equal(history[column].astype(str), expected[column].astype(str)):
            raise ValueError(f"Frozen daily control differs in {column}")
    columns = history.select_dtypes(include="number").columns
    np.testing.assert_allclose(history[columns], expected[columns], rtol=0, atol=1e-7)
    return float(np.max(np.abs(history.equity - expected.equity)))


def validate_frozen_models(protocol):
    expected = {
        (window["name"], seed) for window in protocol["windows"] for seed in protocol["seeds"]
    }
    models = protocol["frozen_models"]
    if (
        len(models) != len(expected)
        or {(item["window"], item["seed"]) for item in models} != expected
    ):
        raise ValueError(
            "Exactly one frozen model is required for every registered window and seed"
        )
    for item in models:
        if file_hash(item["path"]) != item["sha256"]:
            raise ValueError("Frozen model checksum differs from the registered checkpoint")


def compare_to_daily(metrics, daily):
    keys = ["window", "strategy", "seed"]
    names = ["total_return", "net_log_growth", "costs", "turnover"]
    candidate = metrics.loc[metrics.strategy.isin(["double_dqn", "ensemble"])]
    compared = candidate[keys + names].merge(
        daily[keys + names], on=keys, suffixes=("_five_session", "_daily"), validate="one_to_one"
    )
    if len(compared) != len(candidate):
        raise ValueError("A daily control is required for every cadence result")
    for name in names:
        compared[f"{name}_difference"] = (
            compared[f"{name}_five_session"] - compared[f"{name}_daily"]
        )
    return compared


def run_experiment(protocol_path):
    protocol_path = Path(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    CadencedPolicy(lambda observation: 0, protocol["decision_interval_sessions"])
    baseline = Path(protocol["baseline_results"])
    frozen_inputs = {
        protocol["baseline_protocol"]: protocol["baseline_protocol_sha256"],
        str(baseline / "manifest.json"): protocol["baseline_manifest_sha256"],
        str(baseline / "metrics.csv"): protocol["baseline_metrics_sha256"],
        **{
            price_path: protocol["input_sha256"][name]
            for name, price_path in protocol["assets"].items()
        },
    }
    for candidate, digest in frozen_inputs.items():
        if file_hash(candidate) != digest:
            raise ValueError(f"Frozen input checksum differs: {candidate}")
    validate_frozen_models(protocol)
    original = json.loads((baseline / "manifest.json").read_text())
    for name, digest in original["source_sha256"].items():
        if file_hash(Path(__file__).with_name(name)) != digest:
            raise ValueError("The daily DQN implementation must remain unchanged")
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
    ):
        if protocol[key] != original["protocol"][key]:
            raise ValueError(f"The cadence experiment must preserve the daily protocol's {key}")
    identity = {
        "protocol_sha256": file_hash(protocol_path),
        "source_sha256": {
            **original["source_sha256"],
            "multiasset_cadence.py": file_hash(__file__),
        },
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    experiment_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = Path(protocol["output"])
    if output.resolve() == baseline.resolve():
        raise ValueError("Cadence results must not overwrite the daily baseline")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())["experiment_id"] != experiment_id:
            raise ValueError("Existing results belong to a different registered experiment")
        if (output / "decision.json").exists():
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
                    "training_performed": False,
                    "risk_valuation": original["risk_valuation"],
                    "aggregation": original["aggregation"],
                },
                indent=2,
            )
            + "\n"
        )
    torch.set_num_threads(1)
    panel = align_prices(
        {name: load_prices(price_path) for name, price_path in protocol["assets"].items()},
        end=protocol["data_end"],
    )
    daily = pd.read_csv(baseline / "metrics.csv")
    rows = daily.loc[daily.strategy.isin(protocol["references"])].to_dict("records")
    controls, checks = [], []
    (output / "paths").mkdir(exist_ok=True)
    for window in protocol["windows"]:
        _, evaluation, start, end = prepare_fold(panel, window, protocol["lookback"])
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
                for item in protocol["frozen_models"]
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
            label = f"{window['name']}_{strategy}_{seed}"
            control = rollout(environment, policy, start, end)
            expected = pd.read_csv(baseline / "paths" / f"{label}.csv")
            error = verify_daily_control(control, expected)
            controls.append(
                {
                    "window": window["name"],
                    "strategy": strategy,
                    "seed": seed,
                    "transitions": len(control),
                    "maximum_equity_difference": error,
                    "actions_reproduced": True,
                }
            )
            cadence = CadencedPolicy(
                policy, protocol["decision_interval_sessions"], environment.actions.index("hold")
            )
            history = rollout(environment, cadence, start, end)
            held = np.arange(len(history)) % cadence.interval != 0
            if (
                not (history.loc[held, "action"] == "hold").all()
                or (history.loc[held, "cost"] > 1e-8).any()
            ):
                raise RuntimeError("The cadence must hold units between permitted decisions")
            history.to_csv(output / "paths" / f"{label}.csv", index=False, float_format="%.10f")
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
            checks.append(
                {
                    "window": window["name"],
                    "strategy": strategy,
                    "seed": seed,
                    "signals": len(history),
                    "policy_queries": (len(history) - 1) // cadence.interval + 1,
                    "intermediate_holds": int(held.sum()),
                }
            )
            print(f"Finished {label}: net return {100 * rows[-1]['total_return']:.2f}%", flush=True)
    metrics, summary, decision = summarize(pd.DataFrame(rows), protocol)
    compared = compare_to_daily(metrics, daily)
    ensemble = compared.loc[compared.strategy == "ensemble"]
    decision["training_performed"] = False
    decision["daily_controls_verified"] = len(controls)
    decision["improves_daily_ensemble_aggregate_growth"] = bool(
        ensemble.net_log_growth_difference.sum() > 0
    )
    decision["ensemble_windows_with_lower_costs"] = int((ensemble.costs_difference < 0).sum())
    metrics.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    compared.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(controls).to_csv(output / "daily_controls.csv", index=False)
    pd.DataFrame(checks).to_csv(output / "cadence_checks.csv", index=False)
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate one execution cadence around frozen DQN models"
    )
    parser.add_argument("--protocol", default="experiments/multiasset_five_session.json")
    args = parser.parse_args()
    run_experiment(args.protocol)


if __name__ == "__main__":
    main()

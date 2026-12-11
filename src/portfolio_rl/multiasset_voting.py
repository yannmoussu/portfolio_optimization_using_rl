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
from portfolio_rl.multiasset_cadence import (
    CadencedPolicy,
    validate_frozen_models,
    verify_daily_control,
)
from portfolio_rl.multiasset_deep import EnsemblePolicy, load_policy
from portfolio_rl.multiasset_research import path_metrics, prepare_fold, rollout, summarize


class MajorityVotePolicy:
    def __init__(self, policies, action_count, hold_action=0):
        if len(policies) != 3:
            raise ValueError("The registered voting policy requires exactly three networks")
        if (
            isinstance(action_count, bool)
            or not isinstance(action_count, Integral)
            or action_count < 1
            or isinstance(hold_action, bool)
            or not isinstance(hold_action, Integral)
            or not 0 <= hold_action < action_count
        ):
            raise ValueError("Provide a valid action count and hold action index")
        self.policies, self.action_count, self.hold_action = policies, action_count, hold_action
        self.records = []

    def __call__(self, observation):
        values = np.asarray([policy.q_values(observation) for policy in self.policies])
        if values.shape != (3, self.action_count) or not np.isfinite(values).all():
            raise ValueError("Every network must provide one finite Q-value per action")
        votes = values.argmax(axis=1)
        counts = np.bincount(votes, minlength=self.action_count)
        largest = int(counts.max())
        action = int(counts.argmax()) if largest >= 2 else int(self.hold_action)
        self.records.append(
            {
                "query": len(self.records),
                **{f"vote_{index}": int(vote) for index, vote in enumerate(votes)},
                "chosen_action": action,
                "mean_q_action": int(values.mean(axis=0).argmax()),
                "majority_count": largest,
                "unanimous": largest == 3,
                "fallback_hold": largest < 2,
            }
        )
        return action


def compare_ensembles(metrics, baseline):
    columns = ["window", "total_return", "net_log_growth", "costs", "turnover"]
    candidate = metrics.loc[metrics.strategy == "ensemble", columns]
    reference = baseline.loc[baseline.strategy == "ensemble", columns]
    compared = candidate.merge(
        reference,
        on="window",
        how="outer",
        suffixes=("_majority", "_mean_q"),
        indicator=True,
        validate="one_to_one",
    )
    if not (compared._merge == "both").all():
        raise ValueError("Every voting window requires exactly one matching mean-Q reference")
    compared = compared.drop(columns="_merge")
    for column in columns[1:]:
        compared[f"{column}_difference"] = (
            compared[f"{column}_majority"] - compared[f"{column}_mean_q"]
        )
    return compared


def run_experiment(protocol_path):
    protocol_path = Path(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    baseline = Path(protocol["baseline_results"])
    frozen_inputs = {
        protocol["baseline_protocol"]: protocol["baseline_protocol_sha256"],
        str(baseline / "manifest.json"): protocol["baseline_manifest_sha256"],
        str(baseline / "metrics.csv"): protocol["baseline_metrics_sha256"],
        **{path: protocol["input_sha256"][name] for name, path in protocol["assets"].items()},
    }
    for path, digest in frozen_inputs.items():
        if file_hash(path) != digest:
            raise ValueError(f"Frozen comparison input checksum differs: {path}")
    validate_frozen_models(protocol)
    original = json.loads((baseline / "manifest.json").read_text())
    for name, digest in original["source_sha256"].items():
        if file_hash(Path(__file__).with_name(name)) != digest:
            raise ValueError("The frozen five-session implementation must remain unchanged")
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
        "frozen_models",
        "decision_interval_sessions",
        "cadence_rule",
        "observation_rule",
    ):
        if protocol[key] != original["protocol"][key]:
            raise ValueError(f"The voting experiment must preserve its baseline's {key}")
    if len(protocol["seeds"]) != 3 or protocol["training_performed"] is not False:
        raise ValueError("This experiment requires three frozen networks and no training")
    identity = {
        "protocol_sha256": file_hash(protocol_path),
        "source_sha256": {**original["source_sha256"], "multiasset_voting.py": file_hash(__file__)},
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    experiment_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = Path(protocol["output"])
    if output.resolve() == baseline.resolve():
        raise ValueError("Voting results cannot overwrite their baseline")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())["experiment_id"] != experiment_id:
            raise ValueError("Existing results belong to a different registered voting experiment")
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
                    "individual_seed_metrics": "Baseline seeds reused after path checks",
                    "vote_columns": dict(
                        zip((f"vote_{index}" for index in range(3)), protocol["seeds"], strict=True)
                    ),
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
    reference = pd.read_csv(baseline / "metrics.csv")
    rows = reference.loc[reference.strategy != "ensemble"].to_dict("records")
    contexts, controls = [], []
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
            control = rollout(
                environment,
                CadencedPolicy(policy, protocol["decision_interval_sessions"]),
                start,
                end,
            )
            expected = pd.read_csv(baseline / "paths" / f"{window['name']}_{strategy}_{seed}.csv")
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
        contexts.append((window, environment, policies, start, end))
    print(f"Verified {len(controls)} frozen five-session controls before voting", flush=True)
    pd.DataFrame(controls).to_csv(output / "controls.csv", index=False)
    for directory in ("paths", "votes"):
        (output / directory).mkdir(exist_ok=True)
    diagnostics = []
    for window, environment, policies, start, end in contexts:
        hold = environment.actions.index("hold")
        voter = MajorityVotePolicy(policies, environment.action_count, hold)
        cadence = CadencedPolicy(voter, protocol["decision_interval_sessions"], hold)
        history = rollout(environment, cadence, start, end)
        decisions = np.arange(0, len(history), cadence.interval)
        held = np.arange(len(history)) % cadence.interval != 0
        if (
            not (history.loc[held, "action"] == "hold").all()
            or (history.loc[held, "cost"] > 1e-8).any()
        ):
            raise RuntimeError("Voting must preserve the registered execution cadence")
        votes = pd.DataFrame(voter.records)
        if len(votes) != len(decisions):
            raise RuntimeError("Exactly one vote record is required per permitted decision")
        votes.insert(0, "signal_date", history.signal_date.iloc[decisions].to_numpy())
        expected_actions = [environment.actions[index] for index in votes.chosen_action]
        if expected_actions != history.action.iloc[decisions].tolist():
            raise RuntimeError("Vote records differ from the executed allocation actions")
        history.to_csv(
            output / "paths" / f"{window['name']}_ensemble_-1.csv",
            index=False,
            float_format="%.10f",
        )
        votes.to_csv(output / "votes" / f"{window['name']}.csv", index=False)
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
        diagnostics.append(
            {
                "window": window["name"],
                "decisions": len(votes),
                "unanimous_decisions": int(votes.unanimous.sum()),
                "fallback_holds": int(votes.fallback_hold.sum()),
                "actions_different_from_mean_q_at_same_observation": int(
                    (votes.chosen_action != votes.mean_q_action).sum()
                ),
            }
        )
        print(
            f"Majority {window['name']}: net return {100 * rows[-1]['total_return']:.2f}%",
            flush=True,
        )
    metrics, summary, decision = summarize(pd.DataFrame(rows), protocol)
    compared = compare_ensembles(metrics, reference)
    improved = bool(compared.net_log_growth_difference.sum() > 0)
    decision.update(
        {
            "training_performed": False,
            "baseline_controls_verified": len(controls),
            "improves_previous_ensemble_aggregate_growth": improved,
            "retained_candidate": bool(improved and decision["eligible_for_development_promotion"]),
            "voting_or_tie_rule_changed_after_evaluation": False,
        }
    )
    metrics.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    compared.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "vote_summary.csv", index=False)
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Compare one frozen-network majority-vote ensemble"
    )
    parser.add_argument("--protocol", default="experiments/multiasset_majority_vote.json")
    run_experiment(parser.parse_args().protocol)


if __name__ == "__main__":
    main()

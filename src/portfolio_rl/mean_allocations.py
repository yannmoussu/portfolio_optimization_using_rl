import io
import json
from contextlib import redirect_stdout
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_rl import annual_trend as trend
from portfolio_rl.data import file_hash, load_prices
from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import PortfolioCosts, align_prices, validate_weights
from portfolio_rl.multiasset_cadence import verify_daily_control
from portfolio_rl.multiasset_deep import EnsemblePolicy, load_policy
from portfolio_rl.multiasset_research import path_metrics, prepare_fold, rollout
from portfolio_rl.signal_research import completed_study, finish_study

PROTOCOL = Path("experiments/mean_allocations.json")


class AllocationEnvironment(MultiAssetEnvironment):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mixed_action = self.action_count
        self.actions += ("mean_weights",)
        self.action_weights += (None,)
        self.action_count += 1

    def reset(self, start_index=None, end_index=None):
        self.action_weights = self.action_weights[:-1] + (None,)
        return super().reset(start_index, end_index)

    def prepare_target(self, weights):
        target = validate_weights(weights, len(self.panel.assets))
        self.action_weights = self.action_weights[:-1] + (tuple(target),)
        return self.mixed_action

    def step(self, action):
        if action == self.mixed_action and self.action_weights[-1] is None:
            raise ValueError("A mixed order needs a target at the current signal")
        try:
            return super().step(action)
        finally:
            self.action_weights = self.action_weights[:-1] + (None,)


class MeanAllocation:
    def __init__(self, environment, policies):
        self.env = environment
        self.policies = tuple(policies)
        if len(self.policies) != 3:
            raise ValueError("Exactly three frozen policies are required")
        self.votes = []

    def __call__(self, observation):
        env = self.env
        actions = [policy(observation) for policy in self.policies]
        if any(
            isinstance(a, bool) or not isinstance(a, Integral) or not 0 <= a < env.mixed_action
            for a in actions
        ):
            raise ValueError("Votes must be original network actions")
        current = observation[len(env.feature_names) :].astype(float)
        if (
            current.shape != (len(env.panel.assets) + 1,)
            or not np.isfinite(current).all()
            or (current < 0).any()
            or not np.isclose(current.sum(), 1)
        ):
            raise ValueError("Expected finite nonnegative portfolio weights including cash")
        current /= current.sum()
        targets = [
            current[:-1] if env.action_weights[a] is None else env.action_weights[a]
            for a in actions
        ]
        target = np.mean(targets, axis=0)
        unanimous = len(set(actions)) == 1
        chosen = actions[0] if unanimous else env.prepare_target(target)
        self.votes.append(
            {
                "signal_date": str(env.panel.dates[env.index].date()),
                **{f"seed_{i}": env.actions[a] for i, a in enumerate(actions)},
                "unanimous": unanimous,
                **{
                    f"close_{asset}": weight
                    for asset, weight in zip((*env.panel.assets, "cash"), current, strict=True)
                },
                **{
                    f"proposal_{asset}": weight
                    for asset, weight in zip(env.panel.assets, target, strict=True)
                },
                "proposal_cash": max(0.0, 1.0 - target.sum()),
                "action": env.actions[chosen],
            }
        )
        return chosen


def prepare_study():
    protocol = json.loads(PROTOCOL.read_text())
    if file_hash(trend.PROTOCOL) != protocol["parent_protocol_sha256"]:
        raise ValueError("The annual trend protocol has changed")
    parent, _, baseline, identity = trend.prepare_trial()
    archive = Path(parent["output"])
    if file_hash(archive / "manifest.json") != protocol["parent_manifest_sha256"]:
        raise ValueError("The annual trend archive has changed")
    with redirect_stdout(io.StringIO()):
        if not completed_study(archive, identity):
            raise ValueError("A complete annual trend archive is required")
    if (
        protocol["policy"]["seeds"] != baseline["seeds"]
        or baseline["seeds"] != [0, 1, 2]
        or protocol["cost_bps"] != parent["cost_bps"]
        or protocol["primary_bps"] != parent["primary_bps"]
        or protocol["quadratic"] != baseline["costs"]["quadratic"]
        or protocol["comparisons"] != ["mean_q", *parent["comparisons"]]
        or protocol["output"] != "results/mean_allocations"
    ):
        raise ValueError("Only the registered aggregation comparison is supported")
    identity["sources"][Path(__file__).name] = file_hash(__file__)
    identity["mean_allocations_protocol_sha256"] = file_hash(PROTOCOL)
    identity["parent_manifest_sha256"] = protocol["parent_manifest_sha256"]
    return protocol, parent, baseline, identity


def verify_parent(panel, baseline, parent):
    archive = Path(parent["output"])
    leaders = json.loads((archive / "leaders.json").read_text())
    checkpoints = {(m["window"], m["seed"]): m["path"] for m in baseline["frozen_models"]}
    folds, controls = {}, []
    for window in baseline["windows"]:
        name = window["name"]
        training, evaluation, start, end = prepare_fold(panel, window, baseline["lookback"])
        leader, details = trend.training_leader(training, baseline)
        if details != leaders[name]:
            raise ValueError("The training leader or label history differs from the parent")
        schema = MultiAssetEnvironment(evaluation, lookback=baseline["lookback"])
        models = [load_policy(checkpoints[name, seed], schema) for seed in baseline["seeds"]]
        folds[name] = evaluation, start, end, leader, models
        for bps in parent["cost_bps"]:
            costs = PortfolioCosts(bps / 10000, baseline["costs"]["quadratic"])
            env = MultiAssetEnvironment(
                evaluation, costs, baseline["initial_capital"], baseline["lookback"]
            )
            policy = trend.TrendPolicy(
                env, leader, EnsemblePolicy(models), parent["policy"]["trend_sessions"]
            )
            expected = pd.read_csv(archive / "paths" / f"{name}_{bps}_ensemble_-1.csv.gz")
            error = verify_daily_control(rollout(env, policy, start, end), expected)
            controls.append({"window": name, "cost_bps": bps, "maximum_equity_error": error})
    return folds, controls


def paired_spreads(history, controls, capital, comparators):
    logs = np.diff(np.log(np.r_[capital, history.equity]))
    spreads = []
    for name in comparators:
        row = controls.loc[(controls.strategy == name) & (controls.seed == -1)]
        if len(row) != 1:
            raise ValueError("Every comparator must have one matching path")
        previous = pd.read_csv(Path(row.study.item()) / row.path.item())
        for column in ("signal_date", "execution_date", "valuation_date", "valuation_price"):
            if not np.array_equal(history[column].astype(str), previous[column].astype(str)):
                raise ValueError(f"Comparator timing differs in {column}")
        spreads.append(logs - np.diff(np.log(np.r_[capital, previous.equity])))
    return np.column_stack(spreads)


def score_candidate(candidate, archived, baseline, protocol):
    candidate = candidate.copy()
    if not candidate.strategy.eq("mean_weights").all() or not candidate.seed.eq(-1).all():
        raise ValueError("Only one allocation ensemble is under evaluation")
    keys = ["cost_bps", "window"]
    old = archived.loc[archived.strategy == "mean_q"]
    matched = candidate.merge(old, on=keys, validate="one_to_one", suffixes=("", "_old"))
    if (
        len(matched) != len(candidate)
        or len(matched) != len(old)
        or not matched.observations.eq(matched.observations_old).all()
    ):
        raise ValueError("Exactly one matched mean-Q control is required per window and cost")
    common = archived.loc[archived.strategy != "mean_q"]

    def score(ensemble):
        data = pd.concat([common, ensemble.assign(strategy="ensemble")], ignore_index=True)
        metrics, summary, gates = trend.summarize_trial(data, baseline, protocol)
        for frame in (metrics, summary):
            frame.loc[frame.strategy == "ensemble", "strategy"] = ensemble.strategy.iloc[0]
        return metrics, summary, gates

    metrics, summary, gates = score(candidate)
    previous_metrics, previous_summary, _ = score(old)
    metrics = pd.concat(
        [metrics, previous_metrics.loc[previous_metrics.strategy == "mean_q"]], ignore_index=True
    )
    summary = pd.concat(
        [summary, previous_summary.loc[previous_summary.strategy == "mean_q"]], ignore_index=True
    )
    primary = summary.loc[(summary.cost_bps == protocol["primary_bps"]) & (summary.seed == -1)]
    growth = primary.set_index("strategy").summed_net_log_growth
    gates["beats_mean_q"] = bool(growth["mean_weights"] - growth["mean_q"] > trend.TOLERANCE)
    return metrics, summary, gates


def run():
    protocol, parent, baseline, identity = prepare_study()
    output = Path(protocol["output"])
    if completed_study(output, identity):
        return
    archive = Path(parent["output"])
    archived = pd.read_csv(archive / "metrics.csv").drop(columns="excess_log_growth_vs_spy")
    archived.loc[archived.strategy == "ensemble", "strategy"] = "mean_q"
    archived["study"] = str(archive)
    panel = align_prices(
        {name: load_prices(path) for name, path in baseline["assets"].items()},
        end=baseline["data_end"],
    )
    folds, controls = verify_parent(panel, baseline, parent)
    capital = baseline["initial_capital"]
    intervals, signals, votes, rows = [], [], [], []
    uncertainty = parent["uncertainty"]
    output.mkdir(parents=True)
    (output / "paths").mkdir()
    for bps in protocol["cost_bps"]:
        spreads = []
        costs = PortfolioCosts(bps / 10000, protocol["quadratic"])
        for name, (evaluation, start, end, leader, models) in folds.items():
            env = AllocationEnvironment(evaluation, costs, capital, baseline["lookback"])
            fallback = MeanAllocation(env, models)
            policy = trend.TrendPolicy(env, leader, fallback, parent["policy"]["trend_sessions"])
            history = rollout(env, policy, start, end)
            key = {"window": name, "cost_bps": bps}
            relative = f"paths/{name}_{bps}.csv.gz"
            history.to_csv(
                output / relative,
                index=False,
                float_format="%.10f",
                compression={"method": "gzip", "mtime": 0},
            )
            rows.append(
                {
                    **key,
                    "strategy": "mean_weights",
                    "seed": -1,
                    "study": str(output),
                    "path": relative,
                    **path_metrics(history, capital),
                }
            )
            signals.extend({**key, **s} for s in policy.decisions)
            votes.extend({**key, **v} for v in fallback.votes)
            subset = archived.loc[(archived.window == name) & (archived.cost_bps == bps)]
            spreads.append(paired_spreads(history, subset, capital, protocol["comparisons"]))
        bounds = trend.paired_bootstrap(
            spreads, uncertainty["block_sessions"], uncertainty["draws"], uncertainty["seed"]
        )
        points = np.expm1(np.concatenate(spreads).mean(axis=0) * 252)
        for i, other in enumerate(protocol["comparisons"]):
            intervals.append(
                {
                    "cost_bps": bps,
                    "comparator": other,
                    "annualized_relative_growth": points[i],
                    "lower": bounds[0, i],
                    "upper": bounds[1, i],
                }
            )
    metrics, summary, gates = score_candidate(pd.DataFrame(rows), archived, baseline, protocol)
    metrics.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    for name, records in (
        ("signals", signals),
        ("votes", votes),
        ("controls", controls),
        ("paired_intervals", intervals),
    ):
        pd.DataFrame(records).to_csv(output / f"{name}.csv", index=False)
    decision = {
        "candidate": protocol["name"],
        "primary_bps": protocol["primary_bps"],
        "training_updates": 0,
        "verified_mean_q_controls": len(controls),
        "new_paths": len(rows),
        "reused_parent_paths": len(archived),
        "product_screen_passed": gates["positive_aggregate_excess_vs_spy"]
        and gates["enough_positive_windows_vs_spy"],
        "improves_annual_hybrid": gates["beats_mean_q"],
        "eligible_for_development_promotion": all(gates.values()),
        "gates": gates,
        "independent_outperformance_established": False,
        "policy_activated": False,
        "evidence_scope": protocol["evidence_scope"],
    }
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    finish_study(output, identity)
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    run()

import argparse
import json
from collections import deque
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from portfolio_rl.data import file_hash, load_prices
from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import PortfolioCosts, align_prices
from portfolio_rl.multiasset_cadence import validate_frozen_models, verify_daily_control
from portfolio_rl.multiasset_deep import EnsemblePolicy, load_policy
from portfolio_rl.multiasset_research import path_metrics, prepare_fold, reference_policy, rollout
from portfolio_rl.signal_research import completed_study, finish_study, study_identity


class DelayedCadencePolicy:
    def __init__(self, policy, interval=5, delay=0, hold_action=0):
        if isinstance(interval, bool) or not isinstance(interval, Integral) or interval < 1:
            raise ValueError("Decision interval must be a positive integer")
        if isinstance(delay, bool) or not isinstance(delay, Integral) or delay not in (0, 1):
            raise ValueError("Decision delay must be zero or one session")
        self.policy, self.interval, self.delay = policy, int(interval), int(delay)
        self.hold_action = hold_action
        self.reset()

    def reset(self):
        self.signals = 0
        self.pending = deque()

    def __call__(self, observation):
        if self.signals % self.interval == 0:
            self.pending.append((self.signals + self.delay, self.policy(observation)))
        action = self.hold_action
        if self.pending and self.pending[0][0] == self.signals:
            _, action = self.pending.popleft()
        self.signals += 1
        return action

    def cancel_pending(self):
        count = len(self.pending)
        self.pending.clear()
        return count


def summarize_stress(metrics):
    keys = ["window", "cost_bps", "delay_sessions"]
    result = metrics.copy()
    for symbol in ("SPY", "QQQ"):
        baseline = result.loc[result.strategy == f"{symbol}_buy_hold", keys + ["net_log_growth"]]
        baseline = baseline.rename(columns={"net_log_growth": f"{symbol}_log_growth"})
        result = result.merge(baseline, on=keys, how="left", validate="many_to_one")
        if not np.isfinite(result[f"{symbol}_log_growth"]).all():
            raise ValueError("Every stress path requires matching passive benchmark metrics")
        result[f"excess_log_growth_vs_{symbol.lower()}"] = (
            result.net_log_growth - result[f"{symbol}_log_growth"]
        )
    summary = result.groupby(
        ["cost_bps", "delay_sessions", "strategy", "seed"], as_index=False
    ).agg(
        summed_net_log_growth=("net_log_growth", "sum"),
        summed_excess_log_growth_vs_spy=("excess_log_growth_vs_spy", "sum"),
        summed_excess_log_growth_vs_qqq=("excess_log_growth_vs_qqq", "sum"),
        positive_windows_vs_spy=(
            "excess_log_growth_vs_spy",
            lambda values: int((values > 0).sum()),
        ),
        observations=("observations", "sum"),
        costs=("costs", "sum"),
        turnover=("turnover", "sum"),
        cancelled_terminal_orders=("cancelled_terminal_orders", "sum"),
    )
    for symbol in ("spy", "qqq"):
        summary[f"annualized_relative_growth_vs_{symbol}"] = np.expm1(
            summary[f"summed_excess_log_growth_vs_{symbol}"] * 252 / summary.observations
        )
    return result.drop(columns=["SPY_log_growth", "QQQ_log_growth"]), summary


def prepare_stress(protocol_path):
    protocol = json.loads(Path(protocol_path).read_text())
    baseline_path = Path(protocol["baseline_protocol"])
    baseline = json.loads(baseline_path.read_text())
    if protocol["windows"] != baseline["windows"] or protocol["seeds"] != baseline["seeds"]:
        raise ValueError("Stress windows and seeds must preserve the frozen reference")
    if 5 not in protocol["cost_bps"] or 0 not in protocol["decision_delays"]:
        raise ValueError("Stress must include the five-basis-point zero-delay control")
    if baseline["decision_interval_sessions"] != 5:
        raise ValueError("Stress requires the registered five-session reference")
    for delay in protocol["decision_delays"]:
        DelayedCadencePolicy(lambda observation: 0, delay=delay)
    for bps in protocol["cost_bps"]:
        PortfolioCosts(proportional=bps / 10000, quadratic=protocol["quadratic"])
    if (
        baseline["costs"] != {"proportional": 0.0005, "quadratic": protocol["quadratic"]}
        or Path(protocol["output"]).resolve() == Path(protocol["baseline_results"]).resolve()
    ):
        raise ValueError("Stress must preserve the reference cost control and its output")
    validate_frozen_models(baseline)
    manifest_path = Path(protocol["baseline_results"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["protocol_sha256"] != file_hash(baseline_path):
        raise ValueError("Frozen reference protocol checksum differs")
    sources = [Path(__file__), Path(__file__).with_name("signal_research.py")]
    for name, digest in manifest["source_sha256"].items():
        source = Path(__file__).with_name(name)
        if file_hash(source) != digest:
            raise ValueError("Frozen reference implementation checksum differs")
        sources.append(source)
    identity = study_identity(baseline_path, sources)
    control_files = [manifest_path, Path(protocol["baseline_results"]) / "metrics.csv"]
    control_files.extend(
        Path(protocol["baseline_results"]) / "paths" / f"{window['name']}_{strategy}_{seed}.csv"
        for window in protocol["windows"]
        for strategy, seed in [
            *(("double_dqn", seed) for seed in protocol["seeds"]),
            ("ensemble", -1),
        ]
    )
    identity.update(
        {
            "stress_protocol_sha256": file_hash(protocol_path),
            "frozen_models": {item["path"]: item["sha256"] for item in baseline["frozen_models"]},
            "reference_artifacts": {str(path): file_hash(path) for path in control_files},
            "torch": str(torch.__version__),
        }
    )
    return protocol, baseline, identity


def frozen_controls(panel, protocol, baseline):
    models, folds, histories, controls = {}, {}, {}, []
    for window in protocol["windows"]:
        _, evaluation, start, end = prepare_fold(panel, window, baseline["lookback"])
        folds[window["name"]] = evaluation, start, end
        environment = MultiAssetEnvironment(evaluation, PortfolioCosts(**baseline["costs"]))
        policies = []
        for seed in protocol["seeds"]:
            item = next(
                item
                for item in baseline["frozen_models"]
                if item["window"] == window["name"] and item["seed"] == seed
            )
            policies.append(load_policy(item["path"], environment))
        choices = [
            *(("double_dqn", seed, policy) for seed, policy in zip(protocol["seeds"], policies)),
            ("ensemble", -1, EnsemblePolicy(policies)),
        ]
        models[window["name"]] = choices
        for strategy, seed, policy in choices:
            environment = MultiAssetEnvironment(
                evaluation, PortfolioCosts(**baseline["costs"]), baseline["initial_capital"]
            )
            history = rollout(environment, DelayedCadencePolicy(policy), start, end)
            expected = pd.read_csv(
                Path(protocol["baseline_results"])
                / "paths"
                / f"{window['name']}_{strategy}_{seed}.csv"
            )
            error = verify_daily_control(history, expected)
            histories[window["name"], strategy, seed] = history
            controls.append(
                {
                    "window": window["name"],
                    "strategy": strategy,
                    "seed": seed,
                    "maximum_equity_error": error,
                }
            )
    return models, folds, histories, controls


def run(protocol_path="experiments/reference_cost_stress.json"):
    protocol, baseline, identity = prepare_stress(protocol_path)
    output = Path(protocol["output"])
    if completed_study(output, identity):
        return
    panel = align_prices(
        {name: load_prices(path) for name, path in baseline["assets"].items()},
        end=baseline["data_end"],
    )
    models, folds, controls_history, controls = frozen_controls(panel, protocol, baseline)
    output.mkdir(parents=True)
    (output / "paths").mkdir()
    metrics = []
    for bps in protocol["cost_bps"]:
        costs = PortfolioCosts(proportional=bps / 10000, quadratic=protocol["quadratic"])
        for delay in protocol["decision_delays"]:
            for window in protocol["windows"]:
                evaluation, start, end = folds[window["name"]]
                choices = [
                    *models[window["name"]],
                    ("SPY_buy_hold", -1, None),
                    ("QQQ_buy_hold", -1, None),
                ]
                for strategy, seed, policy in choices:
                    cancelled = 0
                    if bps == 5 and delay == 0 and policy is not None:
                        history = controls_history[window["name"], strategy, seed]
                    else:
                        environment = MultiAssetEnvironment(
                            evaluation, costs, baseline["initial_capital"]
                        )
                        wrapped = (
                            DelayedCadencePolicy(policy, delay=delay)
                            if policy is not None
                            else reference_policy(environment, strategy)
                        )
                        history = rollout(environment, wrapped, start, end)
                        if policy is not None:
                            cancelled = wrapped.cancel_pending()
                    path = f"paths/{window['name']}_cost{bps}_delay{delay}_{strategy}_{seed}.csv"
                    history.to_csv(output / path, index=False, float_format="%.10f")
                    metrics.append(
                        {
                            "window": window["name"],
                            "cost_bps": bps,
                            "delay_sessions": delay,
                            "strategy": strategy,
                            "seed": seed,
                            "path": path,
                            "cancelled_terminal_orders": cancelled,
                            "valuation_convention": "close_to_close_terminal_open",
                            "first_signal": str(history.signal_date.iloc[0].date()),
                            "last_valuation": str(history.valuation_date.iloc[-1].date()),
                            **path_metrics(history, baseline["initial_capital"]),
                        }
                    )
    frame, summary = summarize_stress(pd.DataFrame(metrics))
    frame.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(controls).to_csv(output / "controls.csv", index=False)
    decision = {
        "study": protocol["name"],
        "training_performed": False,
        "training_updates": 0,
        "controls_verified": len(controls),
        "metrics_recorded": len(frame),
        "eligible_for_promotion": False,
        "policy_activated": False,
        "independent_outperformance_established": False,
        "checkpoint_selection_performed": False,
        "passive_extra_delay_sessions": 0,
        "terminal_pending_orders": "Cancel orders whose execution falls outside the frozen window",
        "valuation_convention": "close_to_close_terminal_open",
        "interpretation": protocol["interpretation"],
    }
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    finish_study(output, identity)
    print(json.dumps(decision, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Stress the frozen reference without retraining")
    parser.add_argument("--protocol", default="experiments/reference_cost_stress.json")
    run(parser.parse_args(argv).protocol)


if __name__ == "__main__":
    main()

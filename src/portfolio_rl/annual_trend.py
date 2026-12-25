import json
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_rl.cost_robustness import frozen_controls, prepare_stress
from portfolio_rl.data import file_hash, load_prices
from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.future_validation import check_reserved_access
from portfolio_rl.multiasset import PortfolioCosts, align_prices, rebalance_trade
from portfolio_rl.multiasset_cadence import CadencedPolicy
from portfolio_rl.multiasset_research import path_metrics, prepare_fold, reference_policy, rollout
from portfolio_rl.promotion import assess_promotion, validate_frozen_screen
from portfolio_rl.signal_research import completed_study, finish_study, label_rows

TOLERANCE = 1e-10
PROTOCOL = Path("experiments/annual_trend.json")


def training_leader(training, baseline):
    lookback = baseline["lookback"]
    costs = PortfolioCosts(**baseline["costs"])
    environment = MultiAssetEnvironment(training, costs, lookback=lookback)
    signals = np.arange(lookback, len(training.dates) - 6)
    _, targets = label_rows(training, environment._features, signals, horizon=5)
    names = [*training.assets, "cash"]
    means = targets.mean(axis=0)
    weights = np.zeros(len(training.assets))
    scores = {}
    for name, mean in zip(names, means, strict=True):
        target = environment.action_weights[environment.actions.index(name)]
        fee, _ = rebalance_trade(weights, target, costs)
        scores[name] = float(mean + np.log1p(-fee))
    leader = max(scores, key=scores.get)
    return leader, {
        "leader": leader,
        "training_labels": len(signals),
        "last_label_exit": str(training.dates[signals[-1] + 6].date()),
        "training_means": dict(zip(names, means.tolist(), strict=True)),
        "entry_scores": scores,
    }


class TrendPolicy:
    def __init__(self, environment, leader, fallback, horizon=252):
        if not isinstance(horizon, Integral) or isinstance(horizon, bool) or horizon < 1:
            raise ValueError("A positive integer trend horizon is required")
        if leader not in (*environment.panel.assets, "cash"):
            raise ValueError("The training leader must be an asset or cash")
        self.environment, self.leader = environment, leader
        self.fallback, self.horizon = fallback, int(horizon)
        self.decisions = []
        self.cadence = CadencedPolicy(self.choose, 5)

    def __call__(self, observation):
        return self.cadence(observation)

    def choose(self, observation):
        env = self.environment
        index = env.index
        if index < self.horizon:
            raise ValueError("Insufficient trend history at the signal close")
        trend = 0.0
        if self.leader != "cash":
            closes = env.panel.closes[:, env.panel.assets.index(self.leader)]
            trend = float(closes[index] / closes[index - self.horizon] - 1)
        if trend > 0:
            action = env.actions.index(self.leader)
        elif self.fallback is None:
            action = env.actions.index("cash")
        else:
            action = self.fallback(observation)
        self.decisions.append(
            {
                "signal_date": str(env.panel.dates[index].date()),
                "leader": self.leader,
                "trend": trend,
                "fallback_used": trend <= 0,
                "action": env.actions[action],
            }
        )
        return action


def paired_bootstrap(spreads, block_sessions, draws, seed):
    if not spreads or any(
        isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in (block_sessions, draws)
    ):
        raise ValueError("Positive block length, draw count and nonempty windows are required")
    rng = np.random.default_rng(seed)
    sums = None
    marks = 0
    for window in spreads:
        values = np.asarray(window, dtype=float)
        if (
            values.ndim != 2
            or not values.size
            or not np.isfinite(values).all()
            or (sums is not None and values.shape[1] != sums.shape[1])
        ):
            raise ValueError("Each spread matrix must be finite with matching comparators")
        n, columns = values.shape
        if sums is None:
            sums = np.zeros((draws, columns))
        marks += n
        prefix = np.vstack([np.zeros(columns), np.tile(values, (2, 1)).cumsum(axis=0)])
        for offset in range(0, n, block_sessions):
            length = min(block_sessions, n - offset)
            starts = rng.integers(0, n, size=draws)
            sums += prefix[starts + length] - prefix[starts]
    return np.quantile(np.expm1(sums * 252 / marks), [0.025, 0.975], axis=0)


def prepare_trial():
    protocol = json.loads(PROTOCOL.read_text())
    for path, digest in protocol["parents"].items():
        if file_hash(path) != digest:
            raise ValueError(f"Parent protocol changed: {path}")
    stress, baseline, identity = prepare_stress("experiments/reference_cost_stress.json")
    validate_frozen_screen(baseline["promotion"])
    if (
        protocol["policy"]["trend_sessions"] != 252
        or protocol["cost_bps"] != [5, 10, 20]
        or protocol["primary_bps"] != 5
        or protocol["output"] != "results/annual_trend"
    ):
        raise ValueError("This runner supports only the registered annual trend filter")
    check_reserved_access(
        min(window["start"] for window in baseline["windows"]),
        str((pd.Timestamp(baseline["data_end"]) + pd.Timedelta(days=1)).date()),
    )
    for name in ("annual_trend.py", "cost_robustness.py", "promotion.py", "future_validation.py"):
        identity["sources"][name] = file_hash(Path(__file__).with_name(name))
    identity["annual_trend_protocol_sha256"] = file_hash(PROTOCOL)
    return protocol, stress, baseline, identity


def summarize_trial(frame, baseline, protocol):
    independent = [*baseline["references"], "reference_bot", "leader_buy_hold", "trend_cash"]
    cases = [*((name, -1) for name in independent), ("ensemble", -1)]
    cases.extend(("double_dqn", seed) for seed in baseline["seeds"])
    keys = ["cost_bps", "window", "strategy", "seed"]
    expected = {
        (bps, window["name"], name, seed)
        for bps in protocol["cost_bps"]
        for window in baseline["windows"]
        for name, seed in cases
    }
    if (
        len(frame) != len(expected)
        or set(frame[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("Missing or repeated cost, window, strategy or seed")
    if (
        not np.isfinite(frame.select_dtypes(include="number")).all().all()
        or not frame.observations.gt(0).all()
        or frame.groupby("window").observations.nunique().max() != 1
    ):
        raise ValueError("All results must be finite with identical window lengths")
    spy = frame.loc[frame.strategy == "SPY_buy_hold", ["window", "cost_bps", "net_log_growth"]]
    result = frame.merge(
        spy.rename(columns={"net_log_growth": "spy_growth"}),
        on=["window", "cost_bps"],
        validate="many_to_one",
    )
    result["excess_log_growth_vs_spy"] = result.net_log_growth - result.pop("spy_growth")
    summary = result.groupby(["cost_bps", "strategy", "seed"], as_index=False).agg(
        summed_net_log_growth=("net_log_growth", "sum"),
        excess=("excess_log_growth_vs_spy", "sum"),
        wins=("excess_log_growth_vs_spy", lambda x: int((x > TOLERANCE).sum())),
        observations=("observations", "sum"),
        costs=("costs", "sum"),
        turnover=("turnover", "sum"),
        worst_drawdown=("max_drawdown", "min"),
    )
    summary["annualized_relative_growth_vs_spy"] = np.expm1(
        summary.excess * 252 / summary.observations
    )
    primary = summary.loc[summary.cost_bps == protocol["primary_bps"]]
    selected = primary.loc[primary.seed == -1].set_index("strategy")
    candidate = selected.loc["ensemble"]
    growth = selected.summed_net_log_growth
    screen = assess_promotion(
        {
            "growth": float(candidate.summed_net_log_growth - TOLERANCE),
            "excess": float(candidate.excess - TOLERANCE),
            "wins": int(candidate.wins),
        },
        (primary.loc[primary.strategy == "double_dqn", "excess"] - TOLERANCE).tolist(),
        growth.loc[baseline["references"]].tolist(),
        baseline["promotion"],
        len(baseline["seeds"]),
    )
    gates = {name: bool(value) for name, value in screen["gates"].items()}
    for comparator in ("reference_bot", "leader_buy_hold", "trend_cash"):
        gates[f"beats_{comparator}"] = bool(growth["ensemble"] - growth[comparator] > TOLERANCE)
    return result, summary, gates


def evaluate_window(panel, window, models, controls, baseline, protocol, bps, leader, output):
    name = window["name"]
    evaluation, start, end = panel
    costs = PortfolioCosts(proportional=bps / 10000, quadratic=baseline["costs"]["quadratic"])
    capital = baseline["initial_capital"]
    rows, logs, decisions = [], {}, []
    strategies = [
        *models,
        ("trend_cash", -1, None),
        ("reference_bot", -1, next(p for s, _, p in models if s == "ensemble")),
        ("leader_buy_hold", -1, None),
        *((s, -1, None) for s in baseline["references"]),
    ]
    for strategy, seed, model in strategies:
        env = MultiAssetEnvironment(evaluation, costs, capital, baseline["lookback"])
        info = {"cost_bps": bps, "window": name, "strategy": strategy, "seed": seed}
        if strategy == "reference_bot" and bps == protocol["primary_bps"]:
            history = controls[name, "ensemble", -1]
        else:
            if strategy in ("double_dqn", "ensemble", "trend_cash"):
                policy = TrendPolicy(env, leader, model, protocol["policy"]["trend_sessions"])
            elif strategy == "reference_bot":
                policy = CadencedPolicy(model, 5)
            elif strategy == "leader_buy_hold":
                policy = reference_policy(env, f"{leader}_buy_hold")
            else:
                policy = reference_policy(env, strategy)
            history = rollout(env, policy, start, end)
            if isinstance(policy, TrendPolicy):
                decisions.extend({**info, **row} for row in policy.decisions)
        relative = f"paths/{name}_{bps}_{strategy}_{seed}.csv.gz"
        history.to_csv(
            output / relative,
            index=False,
            float_format="%.10f",
            compression={"method": "gzip", "mtime": 0},
        )
        rows.append({**info, "path": relative, **path_metrics(history, capital)})
        if seed == -1:
            logs[strategy] = np.diff(np.log(np.r_[capital, history.equity]))
    spreads = np.column_stack([logs["ensemble"] - logs[other] for other in protocol["comparisons"]])
    return rows, decisions, spreads


def run():
    protocol, stress, baseline, identity = prepare_trial()
    output = Path(protocol["output"])
    if completed_study(output, identity):
        return
    panel = align_prices(
        {name: load_prices(path) for name, path in baseline["assets"].items()},
        end=baseline["data_end"],
    )
    models, folds, histories, controls = frozen_controls(panel, stress, baseline)
    leaders = {}
    for window in baseline["windows"]:
        training, _, _, _ = prepare_fold(panel, window, baseline["lookback"])
        _, leaders[window["name"]] = training_leader(training, baseline)
    output.mkdir(parents=True)
    (output / "paths").mkdir()
    metrics, decisions, intervals = [], [], []
    uncertainty = protocol["uncertainty"]
    for bps in protocol["cost_bps"]:
        spreads = []
        for window in baseline["windows"]:
            name = window["name"]
            rows, calls, daily = evaluate_window(
                folds[name],
                window,
                models[name],
                histories,
                baseline,
                protocol,
                bps,
                leaders[name]["leader"],
                output,
            )
            metrics.extend(rows)
            decisions.extend(calls)
            spreads.append(daily)
        bounds = paired_bootstrap(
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
    frame, summary, gates = summarize_trial(pd.DataFrame(metrics), baseline, protocol)
    frame.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(controls).to_csv(output / "controls.csv", index=False)
    pd.DataFrame(decisions).to_csv(output / "signals.csv", index=False)
    pd.DataFrame(intervals).to_csv(output / "paired_intervals.csv", index=False)
    (output / "leaders.json").write_text(json.dumps(leaders, indent=2) + "\n")
    decision = {
        "candidate": protocol["name"],
        "primary_bps": protocol["primary_bps"],
        "controls_verified": len(controls),
        "paths": len(frame),
        "training_updates": 0,
        "product_screen_passed": gates["positive_aggregate_excess_vs_spy"]
        and gates["enough_positive_windows_vs_spy"],
        "improves_reference_bot": gates["beats_reference_bot"],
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

import argparse
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from portfolio_rl.promotion import validate_frozen_screen


def checked_path(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError(f"Invalid registry path: {relative!r}")
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts or name.as_posix() != relative:
        raise ValueError(f"Unsafe registry path: {relative}")
    current = root
    for part in name.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Symbolic links are not allowed in evidence paths: {relative}")
    if not current.is_file():
        raise ValueError(f"Missing evidence file: {relative}")
    return current


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def check_close(actual, expected, description, atol=1e-8):
    if not np.allclose(actual, expected, rtol=1e-10, atol=atol, equal_nan=False):
        raise ValueError(f"Inconsistent evidence: {description}")


def load_json(root, relative):
    return json.loads(checked_path(root, relative).read_text())


def verify_study(root, study):
    protocol = load_json(root, study["protocol"])
    directory = study["output"]
    manifest = load_json(root, f"{directory}/manifest.json")
    if digest(checked_path(root, study["protocol"])) != manifest["protocol_sha256"]:
        raise ValueError(f"Protocol does not match the recorded study: {directory}")
    metrics = pd.read_csv(checked_path(root, f"{directory}/metrics.csv"))
    summary = pd.read_csv(checked_path(root, f"{directory}/summary.csv"))
    decision = load_json(root, f"{directory}/decision.json")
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
        raise ValueError(f"Missing or duplicate metric rows: {directory}")
    numeric = metrics.select_dtypes(include="number").to_numpy()
    if not np.isfinite(numeric).all() or (metrics.observations <= 0).any():
        raise ValueError(f"Nonfinite or empty study metrics: {directory}")
    check_close(metrics.net_log_growth, np.log1p(metrics.total_return), directory)
    check_close(metrics.net_pnl, metrics.total_return * protocol["initial_capital"], directory)
    baseline = metrics.loc[metrics.strategy == "SPY_buy_hold"].set_index("window")
    excess = metrics.net_log_growth - metrics.window.map(baseline.net_log_growth)
    check_close(metrics.excess_log_growth_vs_spy, excess, f"{directory} excess growth")
    values = metrics.assign(excess=excess)
    aggregate = values.groupby(["strategy", "seed"], as_index=False).agg(
        summed_net_log_growth=("net_log_growth", "sum"),
        summed_excess_log_growth_vs_spy=("excess", "sum"),
        positive_windows_vs_spy=("excess", lambda group: int((group > 0).sum())),
        observations=("observations", "sum"),
        mean_window_turnover=("turnover", "mean"),
        mean_window_costs=("costs", "mean"),
    )
    aggregate["annualized_relative_growth_vs_spy"] = np.expm1(
        aggregate.summed_excess_log_growth_vs_spy * 252 / aggregate.observations
    )
    keys = ["strategy", "seed"]
    if summary.duplicated(keys).any():
        raise ValueError(f"Duplicate summary rows: {directory}")
    expected_summary = aggregate.set_index(keys).sort_index()
    actual_summary = summary.set_index(keys).sort_index()
    if not expected_summary.index.equals(actual_summary.index):
        raise ValueError(f"Summary strategies differ from metrics: {directory}")
    check_close(actual_summary[expected_summary.columns], expected_summary, directory)
    ensemble = aggregate.loc[aggregate.strategy == "ensemble"].iloc[0]
    seeds = aggregate.loc[aggregate.strategy == "double_dqn"]
    passive = aggregate.loc[aggregate.strategy.isin(protocol["references"])]
    gates = {
        "positive_aggregate_excess_vs_spy": bool(ensemble.summed_excess_log_growth_vs_spy > 0),
        "enough_positive_windows_vs_spy": bool(
            ensemble.positive_windows_vs_spy
            >= protocol["promotion"]["minimum_positive_windows_vs_spy"]
        ),
        "each_seed_positive_aggregate_excess_vs_spy": bool(
            len(seeds) == len(protocol["seeds"])
            and (seeds.summed_excess_log_growth_vs_spy > 0).all()
        ),
        "beats_each_passive_reference_in_aggregate": bool(
            ensemble.summed_net_log_growth > passive.summed_net_log_growth.max()
        ),
    }
    validate_frozen_screen(protocol["promotion"])
    if decision["gates"] != gates or decision["eligible_for_development_promotion"] != all(
        gates.values()
    ):
        raise ValueError(f"Decision does not follow the recorded metrics: {directory}")
    if decision.get("independent_outperformance_established") is not False:
        raise ValueError(f"Observed development windows are not independent evidence: {directory}")
    if "improves_previous_ensemble_aggregate_growth" in decision:
        prior = pd.read_csv(checked_path(root, f"{protocol['baseline_results']}/summary.csv"))
        old = prior.loc[prior.strategy == "ensemble"].iloc[0]
        improves = bool(ensemble.summed_net_log_growth > old.summed_net_log_growth)
        if decision["improves_previous_ensemble_aggregate_growth"] != improves:
            raise ValueError(f"Incorrect comparison with the prior bot: {directory}")
        if decision["retained_candidate"] != (all(gates.values()) and improves):
            raise ValueError(f"Incorrect retention decision: {directory}")
    inherited = None
    for row in metrics.itertuples(index=False):
        path = root / directory / "paths" / f"{row.window}_{row.strategy}_{row.seed}.csv"
        if path.is_file():
            continue
        permitted = row.strategy in protocol["references"] or (
            row.strategy == "double_dqn" and protocol.get("training_performed") is False
        )
        if not permitted:
            raise ValueError(f"Missing candidate trajectory: {path.relative_to(root)}")
        if inherited is None:
            source = protocol.get("baseline_results", "results/multiasset_dqn")
            inherited = pd.read_csv(checked_path(root, f"{source}/metrics.csv"))
        original = inherited.loc[
            (inherited.window == row.window)
            & (inherited.strategy == row.strategy)
            & (inherited.seed == row.seed)
        ]
        if len(original) != 1:
            raise ValueError(f"Missing inherited metric: {directory}, {row.window}, {row.strategy}")
        for column in metrics.columns:
            expected_value, value = original.iloc[0][column], getattr(row, column)
            if isinstance(value, (int, float, np.number)):
                check_close(value, expected_value, f"{directory} inherited {column}")
            elif value != expected_value:
                raise ValueError(f"Inconsistent inherited metric: {directory}, {column}")
    return protocol, metrics


def price_inputs(root, protocol):
    result = {}
    for name, relative in protocol["assets"].items():
        path = checked_path(root, relative)
        if digest(path) != protocol["input_sha256"][name]:
            raise ValueError(f"Input checksum mismatch: {relative}")
        frame = pd.read_csv(path, index_col="Date")
        if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
            raise ValueError(f"Invalid input date order: {relative}")
        result[name] = frame
    return result


def economic_path(root, relative, row, protocol, prices):
    history = pd.read_csv(checked_path(root, relative))
    assets = list(protocol["assets"])
    capital = protocol["initial_capital"]
    if len(history) != int(row.observations) or history.empty:
        raise ValueError(f"Wrong trajectory length: {relative}")
    dates = history.valuation_date.astype(str)
    executions = history.execution_date.astype(str)
    signal = history.signal_date.astype(str)
    if not ((signal < executions) & (executions <= dates)).all():
        raise ValueError(f"Noncausal dates in trajectory: {relative}")
    if not signal.is_monotonic_increasing or signal.duplicated().any():
        raise ValueError(f"Unordered trajectory signals: {relative}")
    opening = np.column_stack([prices[name].loc[executions, "Open"] for name in assets])
    marking = np.column_stack([prices[name].loc[dates, "Close"] for name in assets])
    if (
        history.valuation_price.iloc[-1] != "open"
        or not (history.valuation_price.iloc[:-1] == "close").all()
    ):
        raise ValueError(f"Incorrect valuation convention: {relative}")
    marking[-1] = [prices[name].loc[dates.iloc[-1], "Open"] for name in assets]
    shares = history[[f"shares_{name}" for name in assets]].to_numpy()
    values = history[[f"value_{name}" for name in assets]].to_numpy()
    cash, equity = history.cash.to_numpy(), history.equity.to_numpy()
    previous_cash = np.r_[capital, cash[:-1]]
    previous_shares = np.vstack([np.zeros(len(assets)), shares[:-1]])
    if (shares < -1e-12).any() or (cash < -1e-8).any() or (equity <= 0).any():
        raise ValueError(f"Borrowed cash, short positions or nonpositive equity: {relative}")
    opening_equity = previous_cash + (previous_shares * opening).sum(axis=1)
    trade = (shares - previous_shares) * opening
    fractions = trade / opening_equity[:, None]
    costs = protocol["costs"]
    fees = opening_equity * (
        costs["proportional"] * abs(fractions).sum(axis=1)
        + costs["quadratic"] * np.square(fractions).sum(axis=1)
    )
    check_close(values, shares * marking, f"{relative} marked positions", 1e-6)
    check_close(equity, cash + values.sum(axis=1), f"{relative} marked equity", 1e-6)
    check_close(history.cost, fees, f"{relative} transaction fees", 1e-6)
    check_close(
        cash + (shares * opening).sum(axis=1) + fees,
        opening_equity,
        f"{relative} self financing",
        1e-6,
    )
    check_close(history.turnover_fraction, abs(fractions).sum(axis=1), relative)
    check_close(history.net_pnl, np.diff(np.r_[capital, equity]), relative, 1e-6)
    bench_index = assets.index(protocol["benchmark"])
    low, high = 0.0, 1.0
    for _ in range(80):
        middle = (low + high) / 2
        computed = costs["proportional"] * (1 - middle) + costs["quadratic"] * (1 - middle) ** 2
        if middle < computed:
            low = middle
        else:
            high = middle
    initial_fee = capital * (low + high) / 2
    units = (capital - initial_fee) / opening[0, bench_index]
    benchmark = units * marking[:, bench_index]
    check_close(history.benchmark_equity, benchmark, relative, 1e-6)
    check_close(history.benchmark_cost, np.r_[initial_fee, np.zeros(len(history) - 1)], relative)
    rewards = 10000 * (
        np.diff(np.log(np.r_[capital, equity])) - np.diff(np.log(np.r_[capital, benchmark]))
    )
    check_close(history.reward, rewards, f"{relative} rewards", 1e-6)
    returns = np.diff(np.r_[capital, equity]) / np.r_[capital, equity[:-1]]
    volatility = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    check_close(row.total_return, equity[-1] / capital - 1, relative)
    check_close(row.costs, fees.sum(), relative, 1e-6)
    check_close(row.turnover, abs(fractions).sum(), relative)
    check_close(
        row.max_drawdown,
        np.min(np.r_[capital, equity] / np.maximum.accumulate(np.r_[capital, equity]) - 1),
        relative,
    )
    check_close(
        row.sharpe, np.mean(returns) / volatility * math.sqrt(252) if volatility else 0, relative
    )
    check_close(row.reward_sum_bps, rewards.sum(), relative, 1e-6)
    for index, name in enumerate(assets):
        check_close(
            getattr(row, f"mean_weight_{name}"), (values[:, index] / equity).mean(), relative
        )
    check_close(row.mean_weight_cash, (cash / equity).mean(), relative)


def verify(root=".", registry=None, inputs=False, economic=False):
    root = Path(root).resolve()
    if registry is None:
        registry = load_json(root, "experiments/artifact_registry.json")
    elif not isinstance(registry, dict):
        registry = load_json(root, Path(registry).as_posix())
    if registry.get("schema_version") != 1:
        raise ValueError("Unsupported artifact registry version")
    artifacts = registry.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("The artifact registry must identify recorded evidence")
    checked = 0
    for relative, expected in artifacts.items():
        if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError(f"Invalid SHA-256 digest for {relative}")
        if digest(checked_path(root, relative)) != expected:
            raise ValueError(f"Evidence checksum mismatch: {relative}")
        checked += 1
    checked_inputs = 0
    if inputs or economic:
        for relative, expected in registry.get("inputs", {}).items():
            if digest(checked_path(root, relative)) != expected:
                raise ValueError(f"Input checksum mismatch: {relative}")
            checked_inputs += 1
    paths = 0
    studies = registry.get("studies", [])
    for study in studies:
        checked_path(root, f"{study['output']}/manifest.json")
        for path in (root / study["output"]).rglob("*"):
            if path.is_symlink():
                raise ValueError(f"Symbolic links are not allowed in evidence paths: {path}")
            if path.is_file() and path.relative_to(root).as_posix() not in artifacts:
                raise ValueError(f"Unregistered study output: {path.relative_to(root)}")
        protocol, metrics = verify_study(root, study)
        if not economic:
            continue
        prices = price_inputs(root, protocol)
        for row in metrics.itertuples(index=False):
            relative = f"{study['output']}/paths/{row.window}_{row.strategy}_{row.seed}.csv"
            if relative not in artifacts:
                inherited = row.strategy in protocol["references"] or (
                    row.strategy == "double_dqn" and protocol.get("training_performed") is False
                )
                if not inherited:
                    raise ValueError(f"Missing candidate trajectory: {relative}")
                continue
            economic_path(root, relative, row, protocol, prices)
            paths += 1
    return {
        "status": "verified",
        "baseline_revision": registry.get("baseline_revision"),
        "artifacts_verified": checked,
        "inputs_verified": checked_inputs,
        "studies_verified": len(studies),
        "economic_paths_verified": paths,
        "verification_changes_evidence": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify immutable recorded research evidence")
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--inputs", action="store_true")
    parser.add_argument("--economic", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        result = verify(arguments.root, arguments.registry, arguments.inputs, arguments.economic)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Evidence verification failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

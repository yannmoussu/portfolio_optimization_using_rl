import argparse
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_rl.data import file_hash, load_prices
from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.future_validation import check_reserved_access
from portfolio_rl.multiasset import PortfolioCosts, align_prices, rebalance_trade
from portfolio_rl.multiasset_research import path_metrics, prepare_fold, reference_policy, rollout


def label_rows(panel, features, signals, horizon=5):
    raw_signals = np.asarray(signals)
    if (
        raw_signals.ndim != 1
        or raw_signals.dtype.kind not in "iu"
        or not isinstance(horizon, (int, np.integer))
        or isinstance(horizon, (bool, np.bool_))
        or horizon < 1
    ):
        raise ValueError("Label signals and horizon must be positive integer session indices")
    signals = raw_signals.astype(int)
    if not len(signals) or (signals < 0).any() or (signals + horizon + 1 >= len(panel.dates)).any():
        raise ValueError("Labels require complete future opening intervals")
    if len(features) != len(panel.dates) or not np.isfinite(features[signals]).all():
        raise ValueError("Label features must be aligned with the panel and finite")
    growth = np.log(panel.opens[signals + horizon + 1] / panel.opens[signals + 1])
    baseline = growth[:, panel.assets.index("SPY")]
    targets = np.column_stack([growth, np.zeros(len(signals))]) - baseline[:, None]
    return features[signals].copy(), targets


@dataclass
class RidgeForecast:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray
    target_mean: np.ndarray

    @classmethod
    def fit(cls, features, targets, alpha=1.0):
        features, targets = np.asarray(features), np.asarray(targets)
        if (
            not np.isfinite(alpha)
            or alpha <= 0
            or features.ndim != 2
            or len(features) < 2
            or not np.isfinite(features).all()
        ):
            raise ValueError(
                "Ridge fitting requires finite training data and positive regularization"
            )
        if targets.ndim != 2 or targets.shape[0] != len(features) or not np.isfinite(targets).all():
            raise ValueError("Training targets must be aligned and finite")
        mean = features.mean(axis=0)
        scale = np.maximum(features.std(axis=0), 1e-6)
        design = np.clip((features - mean) / scale, -10, 10)
        design_mean = design.mean(axis=0)
        centered = design - design_mean
        target_mean = targets.mean(axis=0)
        coefficients = np.linalg.solve(
            centered.T @ centered + alpha * np.eye(design.shape[1]),
            centered.T @ (targets - target_mean),
        )
        intercept = target_mean - design_mean @ coefficients
        return cls(mean, scale, coefficients, intercept, target_mean)

    def predict(self, features):
        return (
            np.clip((features - self.mean) / self.scale, -10, 10) @ self.coefficients
            + self.intercept
        )


class ForecastAllocation:
    def __init__(self, forecast, environment, interval=5, constant=False):
        if not isinstance(interval, int) or isinstance(interval, bool) or interval < 1:
            raise ValueError("Allocation interval must be a positive number of sessions")
        self.forecast, self.environment = forecast, environment
        self.interval, self.constant, self.calls = interval, constant, 0

    def __call__(self, observation):
        allowed = self.calls % self.interval == 0
        self.calls += 1
        if not allowed:
            return self.environment.actions.index("hold")
        count = len(self.environment.feature_names)
        predicted = (
            self.forecast.target_mean
            if self.constant
            else self.forecast.predict(observation[:count])
        )
        weights = np.maximum(observation[count:-1].astype(float), 0)
        weights /= max(float(weights.sum()), 1.0)
        scores = []
        choices = [*self.environment.panel.assets, "cash"]
        for index, name in enumerate(choices):
            target = np.zeros(len(weights))
            if name != "cash":
                target[index] = 1
            cost, _ = rebalance_trade(weights, target, self.environment.costs)
            scores.append(predicted[index] + np.log1p(-cost))
        return self.environment.actions.index(choices[int(np.argmax(scores))])


def study_identity(protocol_path, sources):
    protocol = json.loads(Path(protocol_path).read_text())
    for asset, path in protocol["assets"].items():
        if file_hash(path) != protocol["input_sha256"][asset]:
            raise ValueError(f"Registered input checksum differs for {asset}")
    source_names = [Path(path).name for path in sources]
    if len(source_names) != len(set(source_names)):
        raise ValueError("Study source names must be unique")
    return {
        "protocol_sha256": file_hash(protocol_path),
        "sources": {Path(path).name: file_hash(path) for path in sources},
        "inputs": protocol["input_sha256"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "dependency_lock_sha256": file_hash("uv.lock"),
        "reference_bot_summary_sha256": file_hash("results/multiasset_five_session/summary.csv"),
    }


def completed_study(output, identity):
    output = Path(output)
    if output.is_symlink():
        raise ValueError("Study directory must not be a symbolic link")
    if not output.exists():
        return False
    manifest_path = output / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("An existing study directory without a complete manifest cannot be reused")
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or manifest.get("identity") != identity:
        raise ValueError("Study provenance differs; use a new protocol and output directory")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or "decision.json" not in artifacts:
        raise ValueError("Study manifest must cover its decision and all saved artifacts")
    for name in artifacts:
        if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Study artifact paths must remain inside the output directory")
    actual = {
        str(path.relative_to(output))
        for path in output.rglob("*")
        if path.is_file() and path != manifest_path
    }
    if actual != set(artifacts):
        raise ValueError("Study artifact inventory differs from its manifest")
    for name, digest in artifacts.items():
        path = output / name
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(output.resolve())
            or not path.is_file()
            or file_hash(path) != digest
        ):
            raise ValueError(f"Study artifact missing or modified: {name}")
    print((output / "decision.json").read_text())
    return True


def finish_study(output, identity):
    output = Path(output)
    if output.is_symlink() or (output / "manifest.json").exists():
        raise ValueError("A completed study manifest cannot be replaced")
    paths = sorted(output.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("Study artifacts must not be symbolic links")
    if not (output / "decision.json").is_file():
        raise ValueError("A study decision must exist before its manifest is completed")
    hashes = {str(path.relative_to(output)): file_hash(path) for path in paths if path.is_file()}
    (output / "manifest.json").write_text(
        json.dumps({"identity": identity, "artifacts": hashes}, indent=2) + "\n"
    )


def run(protocol_path="experiments/signal_diagnostic.json"):
    protocol = json.loads(Path(protocol_path).read_text())
    check_reserved_access(
        min(window["start"] for window in protocol["windows"]),
        str((pd.Timestamp(protocol["data_end"]) + pd.Timedelta(days=1)).date()),
    )
    sources = [
        Path(__file__),
        *[
            Path(__file__).with_name(name)
            for name in (
                "environment.py",
                "multiasset.py",
                "data.py",
                "multiasset_research.py",
                "future_validation.py",
            )
        ],
    ]
    identity = study_identity(protocol_path, sources)
    output = Path(protocol["output"])
    if completed_study(output, identity):
        return
    panel = align_prices(
        {name: load_prices(path) for name, path in protocol["assets"].items()},
        end=protocol["data_end"],
    )
    output.mkdir(parents=True)
    (output / "paths").mkdir()
    metrics, forecasts, fits = [], [], []
    costs = PortfolioCosts(**protocol["costs"])
    horizon = protocol["labels"]["horizon_sessions"]
    interval = protocol["policy"]["decision_interval"]
    for window in protocol["windows"]:
        training, evaluation, start, end = prepare_fold(panel, window, protocol["lookback"])
        train_env = MultiAssetEnvironment(training, costs, lookback=protocol["lookback"])
        signals = np.arange(protocol["lookback"], len(training.dates) - horizon - 1)
        features, targets = label_rows(training, train_env._features, signals, horizon)
        model = RidgeForecast.fit(features, targets, protocol["model"]["alpha"])
        environment = MultiAssetEnvironment(evaluation, costs, lookback=protocol["lookback"])
        score_signals = np.arange(start, len(evaluation.dates) - horizon - 1, interval)
        x_score, y_score = label_rows(evaluation, environment._features, score_signals, horizon)
        predictions = model.predict(x_score)
        forecasts.append(
            {
                "window": window["name"],
                "observations": int(y_score.size),
                "squared_error": float(np.square(predictions - y_score).sum()),
                "constant_squared_error": float(np.square(model.target_mean - y_score).sum()),
                "zero_squared_error": float(np.square(y_score).sum()),
            }
        )
        fits.append(
            {
                "window": window["name"],
                "training_labels": len(signals),
                "last_training_signal": str(training.dates[signals[-1]].date()),
                "last_training_label_exit": str(training.dates[signals[-1] + horizon + 1].date()),
                "first_evaluation_signal": str(evaluation.dates[start].date()),
                "forecast_labels": len(score_signals),
            }
        )
        np.savez_compressed(
            output / f"model_{window['name']}.npz",
            mean=model.mean,
            scale=model.scale,
            coefficients=model.coefficients,
            intercept=model.intercept,
            target_mean=model.target_mean,
        )
        names = [
            "ridge",
            "constant_training_mean",
            "SPY_buy_hold",
            "QQQ_buy_hold",
            "TLT_buy_hold",
            "cash",
            "equal_weight_monthly",
        ]
        for name in names:
            environment = MultiAssetEnvironment(
                evaluation, costs, protocol["initial_capital"], protocol["lookback"]
            )
            policy = (
                ForecastAllocation(
                    model, environment, interval, constant=name == "constant_training_mean"
                )
                if name in names[:2]
                else reference_policy(environment, name)
            )
            history = rollout(environment, policy, start, end)
            history.to_csv(
                output / "paths" / f"{window['name']}_{name}.csv", index=False, float_format="%.10f"
            )
            metrics.append(
                {
                    "window": window["name"],
                    "strategy": name,
                    **path_metrics(history, protocol["initial_capital"]),
                }
            )
    frame = pd.DataFrame(metrics)
    baseline = frame.loc[frame.strategy == "SPY_buy_hold"].set_index("window").net_log_growth
    frame["excess_log_growth_vs_spy"] = frame.net_log_growth - frame.window.map(baseline)
    summary = frame.groupby("strategy").agg(
        net_log_growth=("net_log_growth", "sum"),
        excess=("excess_log_growth_vs_spy", "sum"),
        observations=("observations", "sum"),
        wins=("excess_log_growth_vs_spy", lambda values: int((values > 0).sum())),
    )
    summary["annualized_relative_growth_vs_spy"] = np.expm1(
        summary.excess * 252 / summary.observations
    )
    chosen = summary.loc["ridge"]
    reference = (
        pd.read_csv("results/multiasset_five_session/summary.csv")
        .query("strategy == 'ensemble'")
        .iloc[0]
    )
    gates = {
        "forecast_beats_training_mean": sum(x["squared_error"] for x in forecasts)
        < sum(x["constant_squared_error"] for x in forecasts),
        "positive_aggregate_excess_vs_spy": bool(chosen.excess > 0),
        "at_least_three_winning_windows": bool(chosen.wins >= 3),
        "improves_reference_bot": bool(chosen.net_log_growth > reference.summed_net_log_growth),
    }
    decision = {
        "candidate": protocol["name"],
        "useful_signal_under_registered_diagnostic": all(gates.values()),
        "gates": gates,
        "independent_outperformance_established": False,
        "policy_activated": False,
        "interpretation": protocol["interpretation"]["negative_result"],
    }
    frame.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv")
    pd.DataFrame(forecasts).to_csv(output / "forecast_metrics.csv", index=False)
    (output / "training_bounds.json").write_text(json.dumps(fits, indent=2) + "\n")
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    finish_study(output, identity)
    print(json.dumps(decision, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default="experiments/signal_diagnostic.json")
    run(parser.parse_args().protocol)


if __name__ == "__main__":
    main()

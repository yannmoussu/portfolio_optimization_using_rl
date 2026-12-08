from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_rl.data import Discretizer

FEATURE_COLUMNS = (
    "momentum_5",
    "momentum_20",
    "momentum_60",
    "momentum_120",
    "relative_20",
    "relative_200",
    "volatility_20",
    "volatility_60",
    "drawdown_60",
    "volume_ratio_20",
)


def allocation_dataset(prices):
    close, volume = prices.Close, prices.Volume
    result = pd.DataFrame(index=prices.index)
    for window in (5, 20, 60, 120):
        result[f"momentum_{window}"] = close.pct_change(window)
    for window in (20, 200):
        result[f"relative_{window}"] = close / close.rolling(window).mean() - 1
    for window in (20, 60):
        result[f"volatility_{window}"] = close.pct_change().rolling(window).std()
    result["drawdown_60"] = close / close.rolling(60).max() - 1
    result["volume_ratio_20"] = volume / volume.rolling(20).mean() - 1
    for column in FEATURE_COLUMNS:
        result[f"next_{column}"] = result[column].shift(-1)
    dates = pd.Series(prices.index, index=prices.index)
    result["execution_date"] = dates.shift(-1)
    result["exit_date"] = dates.shift(-2)
    result["signal_price"] = prices.Close
    result["execution_price"] = prices.Open.shift(-1)
    result["exit_price"] = prices.Open.shift(-2)
    result["opening_gap"] = prices.Open.shift(-1) / prices.Close - 1
    result["session_return"] = prices.Close.shift(-1) / prices.Open.shift(-1) - 1
    result["return"] = prices.Open.shift(-2) / prices.Open.shift(-1) - 1
    return result.replace([np.inf, -np.inf], np.nan).dropna()


def fit_market_states(training, dataset, space):
    mapping = {"relative_20": "relative", "volatility_20": "volatility", "momentum_20": "momentum"}
    discretizer = Discretizer.fit(training[list(mapping)].rename(columns=mapping), space.price_bins)
    result = dataset.copy()
    result["market"] = discretizer.transform(result[list(mapping)].rename(columns=mapping))
    next_mapping = {f"next_{name}": replacement for name, replacement in mapping.items()}
    result["next_market"] = discretizer.transform(
        result[list(next_mapping)].rename(columns=next_mapping)
    )
    return result, discretizer


def chronological_window(dataset, start, end, training_years=10):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start >= end:
        raise ValueError("Invalid chronological window")
    training_start = start - pd.DateOffset(years=training_years)
    training = dataset.loc[(dataset.index >= training_start) & (dataset.exit_date < start)]
    evaluation = dataset.loc[(dataset.index >= start) & (dataset.exit_date <= end)]
    if len(training) < 500 or len(evaluation) < 20:
        raise ValueError("Insufficient history for the registered chronological window")
    return training, evaluation


@dataclass
class FeatureScaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, frame):
        values = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Feature values must be finite")
        return cls(values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6))

    def transform(self, frame, prefix=""):
        values = frame[[prefix + name for name in FEATURE_COLUMNS]].to_numpy(dtype=np.float32)
        return np.clip((values - self.mean) / self.scale, -10, 10).astype(np.float32)

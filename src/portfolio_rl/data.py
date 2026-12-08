import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from portfolio_rl.mdp import TabularMDP


def validate_prices(prices):
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Prices require a DatetimeIndex")
    if prices.empty or not set(required).issubset(prices.columns):
        raise ValueError("Expected nonempty adjusted OHLCV data")
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("Dates must be unique and increasing")
    values = prices[required].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any():
        raise ValueError("Prices must be finite and positive; missing values are rejected")
    if (prices.Volume < 0).any() or (prices.High < prices.Low).any():
        raise ValueError("Invalid volume or OHLC range")
    if ((prices.Open > prices.High + 1e-6) | (prices.Open < prices.Low - 1e-6)).any():
        raise ValueError("Open must be inside the daily range")
    if ((prices.Close > prices.High + 1e-6) | (prices.Close < prices.Low - 1e-6)).any():
        raise ValueError("Close must be inside the daily range")
    return prices


def download_prices(path, ticker="SPY", start="2010-01-01", end="2026-01-01"):
    prices = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        multi_level_index=False,
        progress=False,
        threads=False,
    )
    validate_prices(prices)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path, index_label="Date", float_format="%.10f")
    manifest = {
        "ticker": ticker,
        "source": "Yahoo Finance via yfinance",
        "source_url": f"https://finance.yahoo.com/quote/{ticker}/history/",
        "start_inclusive": start,
        "end_exclusive": end,
        "auto_adjust": True,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(prices),
        "first_date": str(prices.index[0].date()),
        "last_date": str(prices.index[-1].date()),
        "sha256": file_hash(path),
    }
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    return prices


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_prices(path):
    prices = validate_prices(pd.read_csv(path, index_col="Date", parse_dates=True))
    manifest_path = Path(path).with_suffix(".json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["sha256"] != file_hash(path):
            raise ValueError("Price file does not match its provenance checksum")
    return prices


def causal_features(prices, window=20, momentum_window=5):
    close = prices.Close
    result = pd.DataFrame(index=prices.index)
    result["relative"] = close / close.rolling(window).mean() - 1
    result["volatility"] = close.pct_change().rolling(window).std()
    result["momentum"] = close.pct_change(momentum_window)
    return result


@dataclass
class Discretizer:
    edges: np.ndarray
    volatility_threshold: float
    neutral: float = 0.002

    @classmethod
    def fit(cls, features, price_bins):
        clean = features.dropna()
        if len(clean) < 100:
            raise ValueError("At least 100 usable training observations are required")
        edges = np.quantile(clean.relative, np.arange(1, price_bins) / price_bins)
        return cls(edges, float(clean.volatility.median()))

    def transform(self, features):
        p = np.searchsorted(self.edges, features.relative.to_numpy(), side="right")
        v = (features.volatility.to_numpy() > self.volatility_threshold).astype(int)
        momentum = features.momentum.to_numpy()
        m = np.where(momentum > self.neutral, 2, np.where(momentum < -self.neutral, 0, 1))
        return (p * 2 + v) * 3 + m


def prepare_transitions(prices, space, train_end="2018-12-31"):
    features = causal_features(prices)
    discretizer = Discretizer.fit(features.loc[:train_end], space.price_bins)
    market = pd.Series(discretizer.transform(features), index=prices.index)
    transitions = features.copy()
    transitions["market"] = market
    transitions["next_market"] = market.shift(-1)
    dates = pd.Series(prices.index, index=prices.index)
    transitions["execution_date"] = dates.shift(-1)
    transitions["exit_date"] = dates.shift(-2)
    transitions["execution_price"] = prices.Open.shift(-1)
    transitions["exit_price"] = prices.Open.shift(-2)
    transitions["return"] = prices.Open.shift(-2) / prices.Open.shift(-1) - 1
    transitions = transitions.dropna()
    transitions[["market", "next_market"]] = transitions[["market", "next_market"]].astype(int)
    return transitions, discretizer


def chronological_split(transitions, train_end="2018-12-31", validation_end="2021-12-31"):
    train_end, validation_end = pd.Timestamp(train_end), pd.Timestamp(validation_end)
    if train_end >= validation_end:
        raise ValueError("Training must end before validation")
    train = transitions.loc[transitions.exit_date <= train_end]
    validation = transitions.loc[
        (transitions.index > train_end) & (transitions.exit_date <= validation_end)
    ]
    test = transitions.loc[transitions.index > validation_end]
    if min(len(train), len(validation), len(test)) < 100:
        raise ValueError("Each chronological split needs at least 100 transitions")
    return train, validation, test


def empirical_model(transitions, space, reward, gamma=0.95):
    reference_price = float(transitions.execution_price.median())
    regimes = (transitions.market.to_numpy() // 3) % 2
    sigma = np.array([transitions.loc[regimes == v, "return"].std() for v in range(2)])
    sigma = np.nan_to_num(sigma, nan=float(transitions["return"].std()))
    outcomes = []
    unseen = []
    for market in range(space.market_states):
        if not (transitions.market == market).any():
            unseen.append(market)
    for state in range(space.states):
        q, _, v, _ = space.decode(state)
        observations = transitions.loc[transitions.market == state % space.market_states]
        if observations.empty:
            observations = transitions
        probabilities = np.full(len(observations), 1 / len(observations))
        returns = observations["return"].to_numpy()
        for action in range(space.actions):
            successors = action * space.market_states + observations.next_market.to_numpy()
            realized = reward.value(q, action, reference_price, reference_price * returns, sigma[v])
            outcomes.append((successors.astype(int), probabilities, realized))
    model = TabularMDP(space, outcomes, gamma)
    metadata = {
        "reference_price": reference_price,
        "sigma": sigma.tolist(),
        "unseen_market_states": unseen,
        "training_transitions": len(transitions),
    }
    return model, metadata

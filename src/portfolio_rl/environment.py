from dataclasses import asdict
from numbers import Integral

import numpy as np
import pandas as pd

from portfolio_rl.multiasset import PortfolioCosts, execute_allocation


class MultiAssetEnvironment:
    def __init__(self, panel, costs=None, initial_capital=10000, lookback=20, benchmark="SPY"):
        if not isinstance(lookback, Integral) or lookback < 5:
            raise ValueError("Lookback must be an integer of at least five sessions")
        if not np.isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError("Starting capital must be finite and positive")
        if benchmark not in panel.assets:
            raise ValueError("The benchmark must belong to the asset universe")
        if len(panel.dates) < lookback + 3:
            raise ValueError("Insufficient sessions for feature warmup and execution")
        self.panel = panel
        self.costs = costs or PortfolioCosts()
        self.initial_capital = float(initial_capital)
        self.lookback = lookback
        self.benchmark = benchmark
        self.actions = ("hold", "cash", *panel.assets, "equal_weight")
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("Asset names must be distinct from the reserved action names")
        self.action_count = len(self.actions)
        assets = len(panel.assets)
        self.action_weights = (
            None,
            (0.0,) * assets,
            *(tuple(float(index == asset) for index in range(assets)) for asset in range(assets)),
            (1 / assets,) * assets,
        )
        features = {}
        for asset, name in enumerate(panel.assets):
            close = pd.Series(panel.closes[:, asset], index=panel.dates)
            returns = close.pct_change(fill_method=None)
            features[f"{name}_return_1"] = returns
            features[f"{name}_momentum_5"] = close.pct_change(5, fill_method=None)
            features[f"{name}_momentum_{lookback}"] = close.pct_change(lookback, fill_method=None)
            features[f"{name}_volatility_{lookback}"] = returns.rolling(lookback).std()
            features[f"{name}_relative_{lookback}"] = close / close.rolling(lookback).mean() - 1
        self.feature_names = tuple(features)
        self._features = pd.DataFrame(features).to_numpy()
        if not np.isfinite(self._features[lookback:]).all():
            raise ValueError("Market features must be finite after warmup")
        self.observation_names = (
            *self.feature_names,
            *(f"weight_{asset}" for asset in panel.assets),
            "weight_cash",
        )
        self.observation_shape = (len(self.observation_names),)
        self.reward_scale = 10000.0
        self._initialized = False
        self._terminated = True

    def reset(self, start_index=None, end_index=None):
        start = self.lookback if start_index is None else start_index
        end = len(self.panel.dates) - 3 if end_index is None else end_index
        if (
            not isinstance(start, Integral)
            or not isinstance(end, Integral)
            or not self.lookback <= start <= end <= len(self.panel.dates) - 3
        ):
            raise ValueError("Episode bounds must preserve feature history and execution sessions")
        self.index, self.end_index = int(start), int(end)
        self._cash = self._benchmark_cash = self.initial_capital
        self._shares = np.zeros(len(self.panel.assets))
        self._benchmark_shares = np.zeros(len(self.panel.assets))
        self._equity = self._benchmark_equity = self.initial_capital
        self._history = []
        self._initialized, self._terminated = True, False
        return self._observation(), {"signal_date": self.panel.dates[self.index]}

    def _observation(self):
        if self._terminated:
            return np.zeros(self.observation_shape, dtype=np.float32)
        values = self._shares * self.panel.closes[self.index]
        equity = self._cash + values.sum()
        observation = np.r_[self._features[self.index], values / equity, self._cash / equity]
        if not np.isfinite(observation).all():
            raise RuntimeError("Observation must be finite")
        return observation.astype(np.float32)

    def step(self, action):
        if not self._initialized or self._terminated:
            raise RuntimeError("Call reset before stepping a new episode")
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, Integral):
            raise ValueError("Action must be an integer index")
        if not 0 <= action < self.action_count:
            raise ValueError("Action index is outside the allocation menu")
        index = self.index
        opening = self.panel.opens[index + 1]
        opening_equity = float(self._cash + self._shares @ opening)
        self._cash, self._shares, cost, trade = execute_allocation(
            self._cash, self._shares, opening, self.action_weights[action], self.costs
        )
        benchmark_cost = 0.0
        if not self._history:
            target = np.zeros(len(self.panel.assets))
            target[self.panel.assets.index(self.benchmark)] = 1.0
            self._benchmark_cash, self._benchmark_shares, benchmark_cost, _ = execute_allocation(
                self._benchmark_cash, self._benchmark_shares, opening, target, self.costs
            )
        terminated = index == self.end_index
        prices = self.panel.opens[index + 2] if terminated else self.panel.closes[index + 1]
        valuation_date = self.panel.dates[index + 2 if terminated else index + 1]
        equity = float(self._cash + self._shares @ prices)
        benchmark_equity = float(self._benchmark_cash + self._benchmark_shares @ prices)
        reward = self.reward_scale * (
            np.log(equity / self._equity) - np.log(benchmark_equity / self._benchmark_equity)
        )
        record = {
            "signal_date": self.panel.dates[index],
            "execution_date": self.panel.dates[index + 1],
            "valuation_date": valuation_date,
            "valuation_price": "open" if terminated else "close",
            "action": self.actions[action],
            "equity": equity,
            "benchmark_equity": benchmark_equity,
            "cash": self._cash,
            "cost": cost,
            "benchmark_cost": benchmark_cost,
            "net_pnl": equity - self._equity,
            "reward": float(reward),
            "turnover_fraction": float(abs(trade).sum() / opening_equity),
        }
        for asset, name in enumerate(self.panel.assets):
            record[f"shares_{name}"] = float(self._shares[asset])
            record[f"value_{name}"] = float(self._shares[asset] * prices[asset])
        self._history.append(record)
        self._equity, self._benchmark_equity = equity, benchmark_equity
        self.index += 1
        self._terminated = terminated
        return self._observation(), float(reward), terminated, False, dict(record)

    @property
    def history(self):
        if not self._initialized:
            raise RuntimeError("Call reset before accessing episode history")
        return pd.DataFrame(self._history)

    def specification(self):
        return {
            "assets": list(self.panel.assets),
            "observation_names": list(self.observation_names),
            "observation_shape": list(self.observation_shape),
            "actions": {
                name: weights
                for name, weights in zip(self.actions, self.action_weights, strict=True)
            },
            "costs": asdict(self.costs),
            "initial_capital": self.initial_capital,
            "lookback_sessions": self.lookback,
            "benchmark": self.benchmark,
            "observation_timing": "Features and portfolio weights use the signal close only",
            "execution_timing": "An action chosen at the signal close executes at the next open",
            "reward": "Net log wealth growth minus benchmark net log growth, in basis points",
            "reward_valuation": "Next close; terminal mark uses the passive reference's last open",
            "terminal_observation": "Zero absorbing observation; another step requires reset",
            "constraints": "Nonnegative allocations, at most 100 percent invested, zero cash yield",
        }

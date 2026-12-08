import json
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from portfolio_rl.data import file_hash, load_prices, validate_prices


@dataclass(frozen=True)
class PortfolioCosts:
    proportional: float = 0.0005
    quadratic: float = 0.0001

    def __post_init__(self):
        if not all(np.isfinite(value) and 0 <= value < 0.1 for value in asdict(self).values()):
            raise ValueError("Cost fractions must be finite and in [0, 0.1)")


@dataclass(frozen=True)
class MarketPanel:
    assets: tuple[str, ...]
    dates: pd.DatetimeIndex
    opens: np.ndarray
    closes: np.ndarray


def align_prices(prices, start=None, end=None):
    if not prices:
        raise ValueError("At least one asset is required")
    frames = {name: validate_prices(frame) for name, frame in prices.items()}
    lower = max(frame.index[0] for frame in frames.values())
    upper = min(frame.index[-1] for frame in frames.values())
    if start is not None:
        lower = max(lower, pd.Timestamp(start))
    if end is not None:
        upper = min(upper, pd.Timestamp(end))
    frames = {name: frame.loc[lower:upper] for name, frame in frames.items()}
    reference = next(iter(frames.values())).index
    if len(reference) < 3:
        raise ValueError("At least three common sessions are required")
    for name, frame in frames.items():
        if not frame.index.equals(reference):
            raise ValueError(f"Trading calendars differ for {name}; missing dates are not filled")
    return MarketPanel(
        tuple(frames),
        reference,
        np.column_stack([frame.Open.to_numpy() for frame in frames.values()]),
        np.column_stack([frame.Close.to_numpy() for frame in frames.values()]),
    )


def validate_weights(weights, assets):
    values = np.asarray(weights, dtype=float)
    if values.shape != (assets,) or not np.isfinite(values).all():
        raise ValueError("Provide one finite target weight per asset")
    if (values < 0).any() or values.sum() > 1 + 1e-12:
        raise ValueError("Weights must be nonnegative and total at most one; no leverage")
    return values / max(float(values.sum()), 1.0)


def rebalance_trade(weights, targets, costs):
    weights = validate_weights(weights, len(targets))
    targets = validate_weights(targets, len(weights))
    cost = 0.0
    for _ in range(100):
        trade = targets * (1 - cost) - weights
        updated = costs.proportional * abs(trade).sum() + costs.quadratic * np.square(trade).sum()
        if abs(updated - cost) < 1e-14:
            cost = float(updated)
            break
        cost = float(updated)
    else:
        raise RuntimeError("Execution cost solver did not converge")
    return cost, targets * (1 - cost) - weights


def execute_allocation(cash, shares, prices, targets, costs):
    shares, prices = np.asarray(shares, dtype=float), np.asarray(prices, dtype=float)
    if (
        shares.ndim != 1
        or shares.shape != prices.shape
        or not len(shares)
        or not np.isfinite(shares).all()
        or not np.isfinite(prices).all()
        or not np.isfinite(cash)
        or cash < 0
        or (shares < 0).any()
        or (prices <= 0).any()
    ):
        raise ValueError("Execution requires finite nonnegative positions and positive prices")
    equity = float(cash + shares @ prices)
    if equity <= 0:
        raise ValueError("Execution requires positive portfolio equity")
    if targets is None:
        return float(cash), shares.copy(), 0.0, np.zeros(len(shares))
    targets = validate_weights(targets, len(shares))
    cost_fraction, trade_fractions = rebalance_trade(shares * prices / equity, targets, costs)
    trade_notional = equity * trade_fractions
    new_shares = equity * targets * (1 - cost_fraction) / prices
    cost = equity * cost_fraction
    new_cash = equity - new_shares @ prices - cost
    if new_cash < -1e-8:
        raise RuntimeError("Rebalancing cannot borrow cash")
    return max(float(new_cash), 0.0), new_shares, cost, trade_notional


def passive_backtest(panel, weights, rebalance="monthly", initial_capital=10000, costs=None):
    targets = validate_weights(weights, len(panel.assets))
    if rebalance not in {"monthly", "never"}:
        raise ValueError("Rebalancing must be monthly or never")
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("Starting capital must be finite and positive")
    costs = costs or PortfolioCosts()
    cash, previous_equity = float(initial_capital), float(initial_capital)
    shares = np.zeros(len(panel.assets))
    records = []
    previous_month = None
    for index in range(len(panel.dates) - 2):
        signal, execution, valuation = panel.dates[index : index + 3]
        opening, closing, exit_prices = (
            panel.opens[index + 1],
            panel.closes[index],
            panel.opens[index + 2],
        )
        signal_equity = cash + shares @ closing
        signal_weights = shares * closing / signal_equity
        equity_before = float(cash + shares @ opening)
        if not np.isclose(equity_before, previous_equity, rtol=1e-12, atol=1e-8):
            raise RuntimeError("Opening equity differs from the preceding valuation")
        month = execution.to_period("M")
        rebalanced = index == 0 or (rebalance == "monthly" and month != previous_month)
        cash, shares, cost, trade_notional = execute_allocation(
            cash, shares, opening, targets if rebalanced else None, costs
        )
        share_changes = trade_notional / opening
        equity_after_trade = float(cash + shares @ opening)
        values = shares * exit_prices
        equity = float(cash + values.sum())
        pnl = equity - equity_before
        record = {
            "signal_date": signal,
            "execution_date": execution,
            "valuation_date": valuation,
            "equity_before": equity_before,
            "equity": equity,
            "cash": cash,
            "cost": cost,
            "net_pnl": pnl,
            "gross_pnl": pnl + cost,
            "portfolio_return": pnl / equity_before,
            "turnover_fraction": float(abs(trade_notional).sum() / equity_before),
            "rebalanced": rebalanced,
        }
        for asset, name in enumerate(panel.assets):
            record.update(
                {
                    f"shares_{name}": float(shares[asset]),
                    f"trade_{name}": float(share_changes[asset]),
                    f"trade_notional_{name}": float(trade_notional[asset]),
                    f"value_{name}": float(values[asset]),
                    f"weight_{name}": float(values[asset] / equity),
                    f"execution_weight_{name}": float(
                        shares[asset] * opening[asset] / equity_after_trade
                    ),
                    f"signal_weight_{name}": float(signal_weights[asset]),
                }
            )
        records.append(record)
        previous_equity, previous_month = equity, month
    path = pd.DataFrame(records).set_index("valuation_date")
    if not np.allclose(initial_capital + path.net_pnl.cumsum(), path.equity):
        raise RuntimeError("Self-financing accounting identity failed")
    return path


def passive_metrics(path, initial_capital=10000):
    equity = np.r_[initial_capital, path.equity.to_numpy()]
    returns = path.portfolio_return
    volatility = float(returns.std(ddof=1))
    return {
        "net_pnl": float(equity[-1] - initial_capital),
        "total_return": float(equity[-1] / initial_capital - 1),
        "annual_return": float((equity[-1] / initial_capital) ** (252 / len(path)) - 1),
        "sharpe": float(returns.mean() / volatility * np.sqrt(252)) if volatility > 0 else 0.0,
        "max_drawdown": float(np.min(equity / np.maximum.accumulate(equity) - 1)),
        "costs": float(path.cost.sum()),
        "turnover": float(path.turnover_fraction.sum()),
        "rebalances": int(path.rebalanced.sum()),
        "observations": len(path),
    }


def run_passive_comparison(
    price_paths,
    output,
    start="2022-01-01",
    end="2025-12-31",
    weights=None,
    rebalance="monthly",
    initial_capital=10000,
    costs=None,
    benchmark="SPY",
):
    costs = costs or PortfolioCosts()
    if benchmark not in price_paths:
        raise ValueError("The benchmark must be included among the input assets")
    panel = align_prices(
        {name: load_prices(path) for name, path in price_paths.items()}, start, end
    )
    targets = validate_weights(
        np.full(len(panel.assets), 1 / len(panel.assets)) if weights is None else weights,
        len(panel.assets),
    )
    strategies = {
        "fixed_weight_portfolio": {
            "weights": targets.tolist(),
            "rebalance": rebalance,
            "file": "portfolio.csv",
        }
    }
    for name in (benchmark, *(asset for asset in panel.assets if asset != benchmark)):
        asset_weights = np.zeros(len(panel.assets))
        asset_weights[panel.assets.index(name)] = 1.0
        strategies[f"{name}_buy_hold"] = {
            "weights": asset_weights.tolist(),
            "rebalance": "never",
            "file": "benchmark.csv"
            if name == benchmark
            else f"buy_hold_{quote(name, safe='')}.csv",
        }
    paths = {
        name: passive_backtest(
            panel, strategy["weights"], strategy["rebalance"], initial_capital, costs
        )
        for name, strategy in strategies.items()
    }
    portfolio = paths["fixed_weight_portfolio"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, path in paths.items():
        path.to_csv(output / strategies[name]["file"], float_format="%.10f")
    summary = pd.DataFrame(
        [
            {"strategy": name, **passive_metrics(path, initial_capital)}
            for name, path in paths.items()
        ]
    )
    benchmark_return = summary.loc[
        summary.strategy == f"{benchmark}_buy_hold", "total_return"
    ].iloc[0]
    summary["excess_return_vs_benchmark"] = summary.total_return - benchmark_return
    summary.to_csv(output / "summary.csv", index=False)
    manifest = {
        "purpose": "Fixed portfolio and individual-asset buy-and-hold; no parameter selection",
        "assets": list(panel.assets),
        "weights": targets.tolist(),
        "cash_target": max(0.0, float(1 - targets.sum())),
        "rebalance": rebalance,
        "rebalancing_rule": "Entry and the first available execution open of each month",
        "initial_capital": initial_capital,
        "costs": asdict(costs),
        "benchmark": benchmark,
        "strategies": strategies,
        "excess_return_definition": "Difference in cumulative net returns against the benchmark",
        "requested_start": str(start),
        "requested_end": str(end),
        "first_signal": str(portfolio.signal_date.iloc[0].date()),
        "first_execution": str(portfolio.execution_date.iloc[0].date()),
        "last_valuation": str(portfolio.index[-1].date()),
        "observations": len(portfolio),
        "execution": "Close signal, next adjusted open trade, following adjusted open valuation",
        "accounting": "Fractional adjusted units; zero cash yield; terminal mark to market",
        "alignment": "Common coverage; identical calendars required; no missing prices filled",
        "source_sha256": file_hash(__file__),
        "inputs": {},
    }
    for name, path in price_paths.items():
        sidecar = Path(path).with_suffix(".json")
        provenance = json.loads(sidecar.read_text()) if sidecar.exists() else None
        manifest["inputs"][name] = {"sha256": file_hash(path), "provenance": provenance}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return summary

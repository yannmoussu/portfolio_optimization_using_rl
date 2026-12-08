from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_rl.mdp import TabularMDP


@dataclass(frozen=True)
class AllocationCosts:
    proportional: float = 0.0005
    quadratic: float = 0.0001
    band: float = 0.05

    def __post_init__(self):
        if not 0 <= self.proportional < 0.1 or not 0 <= self.quadratic < 0.1:
            raise ValueError("Invalid execution costs")
        if not 0 <= self.band <= 1:
            raise ValueError("Invalid rebalancing band")


def allocation_step(weight, target, market_return, costs, cash_return=0.0):
    weight, target, market_return, cash_return = np.broadcast_arrays(
        np.asarray(weight, dtype=float),
        np.asarray(target, dtype=float),
        np.asarray(market_return, dtype=float),
        np.asarray(cash_return, dtype=float),
    )
    if not all(np.isfinite(x).all() for x in (weight, target, market_return, cash_return)):
        raise ValueError("Allocation inputs must be finite")
    if ((weight < 0) | (weight > 1) | (target < 0) | (target > 1)).any():
        raise ValueError("Long-only weights must lie in [0, 1]")
    if (market_return <= -1).any() or (cash_return <= -1).any():
        raise ValueError("Returns must exceed -100 percent")
    target = np.where(abs(target - weight) < costs.band, weight, target)
    cost = np.zeros_like(weight)
    for _ in range(10):
        trade = target * (1 - cost) - weight
        cost = costs.proportional * abs(trade) + costs.quadratic * trade**2
    trade = target * (1 - cost) - weight
    growth = (1 - cost) * (1 + target * market_return + (1 - target) * cash_return)
    next_weight = target * (1 + market_return) * (1 - cost) / growth
    return growth - 1, np.clip(next_weight, 0, 1), cost, trade


def signal_step(weight, target, opening_gap, session_return, market_return, costs):
    opening_weight = weight * (1 + opening_gap) / (1 + weight * opening_gap)
    net, _, cost, trade = allocation_step(opening_weight, target, market_return, costs)
    executed = (opening_weight + trade) / (1 - cost)
    next_signal_weight = executed * (1 + session_return) / (1 + executed * session_return)
    return net, np.clip(next_signal_weight, 0, 1), cost, trade


def allocation_model(transitions, space, costs, gamma=0.99):
    outcomes = []
    unseen = []
    for state in range(space.states):
        q, _, _, _ = space.decode(state)
        observations = transitions.loc[transitions.market == state % space.market_states]
        if observations.empty:
            observations = transitions
            if q == 0:
                unseen.append(state % space.market_states)
        returns = observations["return"].to_numpy()
        probabilities = np.full(len(observations), 1 / len(observations))
        for action in range(space.actions):
            net, next_weight, _, _ = signal_step(
                q / space.inventory_cap,
                action / space.inventory_cap,
                observations.opening_gap.to_numpy(),
                observations.session_return.to_numpy(),
                returns,
                costs,
            )
            next_q = np.rint(next_weight * space.inventory_cap).astype(int)
            successors = next_q * space.market_states + observations.next_market.to_numpy()
            reward = 10000 * (np.log1p(net) - np.log1p(returns))
            outcomes.append((successors.astype(int), probabilities, reward))
    return TabularMDP(space, outcomes, gamma), {"unseen_market_states": unseen}


def allocation_backtest(transitions, policy, costs=None, initial_capital=10000):
    if transitions.empty or initial_capital <= 0:
        raise ValueError("Require nonempty transitions and positive starting capital")
    costs = costs or AllocationCosts()
    equity, cash, shares = float(initial_capital), float(initial_capital), 0.0
    rows = []
    previous_exit = None
    for decision_date, row in transitions.iterrows():
        if previous_exit is not None and row.execution_date != previous_exit:
            raise ValueError("Backtest transitions must form a continuous opening-price path")
        signal_weight = float(
            np.clip(shares * row.signal_price / (cash + shares * row.signal_price), 0, 1)
        )
        target = float(policy(row, signal_weight))
        start = cash + shares * row.execution_price
        if not np.isclose(start, equity):
            raise RuntimeError("Opening equity must equal the preceding valuation")
        weight = float(np.clip(shares * row.execution_price / start, 0, 1))
        net, next_weight, cost, trade = allocation_step(weight, target, row["return"], costs)
        shares = start * float(weight + trade) / row.execution_price
        cash = start * (1 - float(cost)) - shares * row.execution_price
        if cash < -1e-7:
            raise RuntimeError("Execution cannot borrow cash")
        cash = max(cash, 0.0)
        equity = cash + shares * row.exit_price
        executed_weight = float((weight + trade) / (1 - cost))
        rows.append(
            {
                "decision_date": decision_date,
                "execution_date": row.execution_date,
                "exit_date": row.exit_date,
                "weight_before": weight,
                "signal_weight": signal_weight,
                "target": target,
                "executed_weight": executed_weight,
                "next_weight": float(next_weight),
                "turnover_fraction": float(abs(trade)),
                "cost": float(cost) * start,
                "net_pnl": equity - start,
                "gross_pnl": equity - start + float(cost) * start,
                "equity": equity,
                "cash": equity * (1 - float(next_weight)),
                "portfolio_return": float(net),
                "market_return": row["return"],
            }
        )
        previous_exit = row.exit_date
    path = pd.DataFrame(rows).set_index("exit_date")
    if not np.allclose(initial_capital + path.net_pnl.cumsum(), path.equity):
        raise RuntimeError("Self-financing identity failed")
    return path


def allocation_metrics(path, initial_capital=10000):
    returns = path.portfolio_return.to_numpy()
    equity = np.r_[initial_capital, path.equity.to_numpy()]
    standard_deviation = returns.std(ddof=1)
    return {
        "net_pnl": float(equity[-1] - initial_capital),
        "total_return": float(equity[-1] / initial_capital - 1),
        "log_return": float(np.log(equity[-1] / initial_capital)),
        "annual_return": float((equity[-1] / initial_capital) ** (252 / len(path)) - 1),
        "sharpe": float(returns.mean() / standard_deviation * np.sqrt(252))
        if standard_deviation > 0
        else 0.0,
        "max_drawdown": float(np.min(equity / np.maximum.accumulate(equity) - 1)),
        "costs": float(path.cost.sum()),
        "turnover": float(path.turnover_fraction.sum()),
        "mean_exposure": float(path.executed_weight.mean()),
        "observations": len(path),
    }


class TabularAllocationPolicy:
    def __init__(self, policy, space):
        self.policy, self.space = policy, space

    def __call__(self, row, weight):
        q = int(np.rint(weight * self.space.inventory_cap))
        state = q * self.space.market_states + int(row.market)
        return self.policy[state] / self.space.inventory_cap


def allocation_heuristics():
    return {
        "buy_hold": lambda row, weight: 1.0,
        "cash": lambda row, weight: 0.0,
        "trend_200": lambda row, weight: float(row.relative_200 > 0),
        "vol_target": lambda row, weight: min(
            1.0, 0.15 / max(row.volatility_20 * np.sqrt(252), 1e-8)
        ),
    }

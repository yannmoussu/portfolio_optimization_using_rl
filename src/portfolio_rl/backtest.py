import numpy as np
import pandas as pd


def backtest(transitions, policy, space, reward, initial_capital=10000.0):
    if transitions.empty or initial_capital <= 0:
        raise ValueError("Require observations and positive initial capital")
    cash, inventory = float(initial_capital), 0
    rows = []
    for decision_date, row in transitions.iterrows():
        price, exit_price = row.execution_price, row.exit_price
        state = inventory * space.market_states + int(row.market)
        requested = int(policy[state])
        if not 0 <= requested <= space.inventory_cap:
            raise ValueError("Policy action outside inventory bounds")
        action = requested
        while action >= 0:
            delta = action - inventory
            required_cash = (
                delta * price + reward.cost(delta, price) + reward.carrying * action * price
            )
            if required_cash <= cash + 1e-10:
                break
            action -= 1
        if action < 0:
            raise ValueError("No feasible inventory after execution costs")
        delta = action - inventory
        cost = float(reward.cost(delta, price))
        carry = float(reward.carrying * action * price)
        cash -= delta * price + cost + carry
        if cash < -1e-8:
            raise ValueError("Insufficient cash to cover execution and carrying costs")
        gross = action * (exit_price - price)
        penalty = reward.penalty(action, price, row.volatility)
        net = gross - cost - carry
        equity = cash + action * exit_price
        rows.append(
            {
                "decision_date": decision_date,
                "execution_date": row.execution_date,
                "exit_date": row.exit_date,
                "inventory_before": inventory,
                "inventory": action,
                "requested_inventory": requested,
                "delta": delta,
                "price": price,
                "gross_pnl": gross,
                "cost": cost,
                "carrying_cost": carry,
                "risk_penalty": penalty,
                "net_pnl": net,
                "reward": net - penalty,
                "equity": equity,
                "cash": cash,
                "volatility": row.volatility,
            }
        )
        inventory = action
    result = pd.DataFrame(rows).set_index("exit_date")
    previous = np.r_[initial_capital, result.equity.to_numpy()[:-1]]
    result["portfolio_return"] = result.net_pnl / previous
    if not np.allclose(initial_capital + result.net_pnl.cumsum(), result.equity):
        raise ValueError("Self-financing accounting identity failed")
    return result


def performance(path, initial_capital=10000.0):
    returns = path.portfolio_return
    equity = np.r_[initial_capital, path.equity.to_numpy()]
    volatility = float(returns.std(ddof=1))
    var = float(np.quantile(returns, 0.05))
    tail = returns[returns <= var]
    return {
        "net_pnl": float(path.net_pnl.sum()),
        "gross_pnl": float(path.gross_pnl.sum()),
        "total_return": float(equity[-1] / initial_capital - 1),
        "annual_return": float((equity[-1] / initial_capital) ** (252 / len(path)) - 1),
        "annual_volatility": volatility * np.sqrt(252),
        "sharpe": float(returns.mean() / volatility * np.sqrt(252)) if volatility > 0 else 0.0,
        "max_drawdown": float(np.min(equity / np.maximum.accumulate(equity) - 1)),
        "daily_var_95": -var,
        "daily_es_95": -float(tail.mean()),
        "costs": float(path.cost.sum()),
        "reward": float(path.reward.sum()),
        "turnover": float((path.delta.abs() * path.price).sum() / initial_capital),
        "mean_inventory": float(path.inventory.mean()),
        "constrained_actions": int((path.inventory != path.requested_inventory).sum()),
        "observations": len(path),
    }

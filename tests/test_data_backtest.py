import json

import numpy as np
import pandas as pd
import pytest

from portfolio_rl.backtest import backtest, performance
from portfolio_rl.data import (
    causal_features,
    chronological_split,
    empirical_model,
    file_hash,
    load_prices,
    prepare_transitions,
    validate_prices,
)
from portfolio_rl.mdp import Reward, StateSpace


def prices_fixture():
    rng = np.random.default_rng(42)
    index = pd.bdate_range("2010-01-01", periods=1700)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(index))))
    return pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1000},
        index=index,
    )


def test_future_prices_cannot_change_training_features_or_calibration():
    original = prices_fixture()
    altered = original.copy()
    altered.loc["2013-01-01":, ["Open", "High", "Low", "Close"]] *= 3
    before = causal_features(original)
    after = causal_features(altered)
    pd.testing.assert_frame_equal(before.loc[:"2012-12-31"], after.loc[:"2012-12-31"])
    space = StateSpace(2, 4)
    first, first_bins = prepare_transitions(original, space, "2012-12-31")
    second, second_bins = prepare_transitions(altered, space, "2012-12-31")
    assert np.array_equal(first_bins.edges, second_bins.edges)
    assert first_bins.volatility_threshold == second_bins.volatility_threshold
    train, validation, test = chronological_split(first, "2012-12-31", "2014-12-31")
    other_train, _, _ = chronological_split(second, "2012-12-31", "2014-12-31")
    pd.testing.assert_frame_equal(train, other_train)
    assert train.exit_date.max() < validation.index.min()
    assert validation.exit_date.max() < test.index.min()
    assert (first.index < first.execution_date).all()
    assert (first.execution_date < first.exit_date).all()
    model, metadata = empirical_model(train, space, Reward())
    assert metadata["training_transitions"] == len(train)
    assert np.allclose(model.transition.sum(axis=1), 1)


def test_backtest_self_financing_costs_and_mark_to_market():
    space = StateSpace(2, 2)
    transitions = pd.DataFrame(
        {
            "market": [0, 0],
            "execution_price": [100.0, 110.0],
            "exit_price": [110.0, 90.0],
            "execution_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "exit_date": pd.to_datetime(["2024-01-03", "2024-01-04"]),
            "volatility": [0.01, 0.01],
        },
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
    )
    reward = Reward(proportional=0.001, quadratic=0.0, risk=0)
    policy = np.full(space.states, 2)
    path = backtest(transitions, policy, space, reward, initial_capital=1000)
    assert path.net_pnl.tolist() == pytest.approx([19.8, -40])
    assert path.cash.tolist() == pytest.approx([799.8, 799.8])
    assert path.equity.iloc[-1] == pytest.approx(979.8)
    assert performance(path, 1000)["net_pnl"] == pytest.approx(-20.2)
    cash_path = backtest(transitions, np.zeros(space.states, dtype=int), space, reward)
    assert cash_path.net_pnl.sum() == 0
    assert performance(cash_path)["sharpe"] == 0
    constrained = backtest(transitions, policy, space, reward, initial_capital=150)
    assert constrained.inventory.tolist() == [1, 1]
    assert (constrained.cash >= 0).all()
    risk_path = backtest(transitions, policy, space, Reward(risk=1), initial_capital=1000)
    no_risk = backtest(transitions, policy, space, Reward(risk=0), initial_capital=1000)
    assert np.array_equal(risk_path.equity, no_risk.equity)
    assert np.all(risk_path.reward < no_risk.reward)
    carrying = Reward(proportional=0, quadratic=0, risk=0, carrying=0.1)
    funded = backtest(transitions, policy, space, carrying, initial_capital=205)
    assert funded.inventory.tolist() == [1, 1]
    assert (funded.cash >= 0).all()


def test_bad_prices_and_modified_dataset_are_rejected(tmp_path):
    prices = prices_fixture()
    with pytest.raises(ValueError):
        validate_prices(prices.iloc[::-1])
    invalid = prices.copy()
    invalid.iloc[20, 0] = np.nan
    with pytest.raises(ValueError):
        validate_prices(invalid)
    path = tmp_path / "prices.csv"
    prices.to_csv(path, index_label="Date")
    path.with_suffix(".json").write_text(json.dumps({"sha256": file_hash(path)}))
    load_prices(path)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        load_prices(path)

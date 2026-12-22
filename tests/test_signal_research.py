import json

import numpy as np
import pandas as pd
import pytest

from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import MarketPanel, rebalance_trade

pytest.importorskip("torch")
research = pytest.importorskip("portfolio_rl.multiasset_research")
signal = pytest.importorskip("portfolio_rl.signal_research")
rollout = research.rollout
ForecastAllocation = signal.ForecastAllocation
RidgeForecast = signal.RidgeForecast
completed_study = signal.completed_study
finish_study = signal.finish_study
label_rows = signal.label_rows


def test_five_session_labels_use_next_open_and_purge_the_training_boundary():
    dates = pd.bdate_range("2020-01-01", periods=35)
    opens = np.column_stack([np.exp(np.arange(35) * value) for value in (0.01, 0.02, -0.01)])
    panel = MarketPanel(("SPY", "QQQ", "TLT"), dates, opens, opens)
    features = np.arange(35 * 15).reshape(35, 15)
    cutoff = 25
    signals = np.arange(20, cutoff - 6)
    assert len(signals) == 0
    signals = np.arange(5, cutoff - 6)
    training = MarketPanel(panel.assets, dates[:cutoff], opens[:cutoff], opens[:cutoff])
    x, y = label_rows(training, features[:cutoff], signals)
    assert np.array_equal(x, features[signals])
    assert np.allclose(y, [0.0, 0.05, -0.10, -0.05])
    assert dates[signals[-1] + 6] < dates[cutoff]
    altered = opens.copy()
    altered[cutoff:] *= 100
    other = MarketPanel(panel.assets, dates, altered, altered)
    _, same = label_rows(other, features, signals)
    assert np.array_equal(y, same)
    with pytest.raises(ValueError, match="complete future"):
        label_rows(training, features[:cutoff], [cutoff - 6])


def test_ridge_uses_training_only_normalization_and_predicts_without_refitting():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(200, 15))
    targets = np.column_stack([np.zeros(200), x[:, 0] * 0.02, x[:, 1] * 0.01, -x[:, 0]])
    model = RidgeForecast.fit(x, targets)
    mean = model.mean.copy()
    assert np.array_equal(mean, x.mean(axis=0))
    prediction = model.predict(x)
    assert np.square(prediction - targets).mean() < np.square(targets - targets.mean(axis=0)).mean()
    model.predict(np.ones((10, 15)) * 1e6)
    assert np.array_equal(mean, model.mean)
    assert np.array_equal(prediction[:, 0], np.zeros(200))


def test_completed_diagnostic_rejects_modified_artifact(tmp_path):
    from hashlib import sha256

    path = tmp_path / "decision.json"
    path.write_text("{}")
    manifest = {
        "identity": {"fixed": 1},
        "artifacts": {"decision.json": sha256(path.read_bytes()).hexdigest()},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert completed_study(tmp_path, {"fixed": 1})
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="modified"):
        completed_study(tmp_path, {"fixed": 1})


def test_ridge_intercept_centers_the_clipped_training_design():
    x = np.zeros((300, 2))
    x[-1] = [1000, -1000]
    targets = np.column_stack([x[:, 0] * 0.1, x[:, 1] * 0.02])
    model = RidgeForecast.fit(x, targets)
    design = np.clip((x - model.mean) / model.scale, -10, 10)
    assert not np.allclose(design.mean(axis=0), 0)
    assert np.allclose(model.predict(x).mean(axis=0), targets.mean(axis=0))
    assert np.array_equal(model.target_mean, targets.mean(axis=0))


def forecast_fixture():
    return RidgeForecast(
        np.zeros(15),
        np.ones(15),
        np.zeros((15, 4)),
        np.array([0, 0.02, -1, -1]),
        np.zeros(4),
    )


def market_fixture(periods=35):
    dates = pd.bdate_range("2020-01-01", periods=periods)
    prices = np.full((periods, 3), 100.0)
    return MarketPanel(("SPY", "QQQ", "TLT"), dates, prices.copy(), prices.copy())


def test_constant_comparator_uses_training_mean_not_the_fitted_intercept():
    environment = MultiAssetEnvironment(market_fixture())
    observation, _ = environment.reset(20)
    model = forecast_fixture()
    assert ForecastAllocation(model, environment)(observation) == environment.actions.index("QQQ")
    assert ForecastAllocation(model, environment, constant=True)(observation) == (
        environment.actions.index("cash")
    )


def test_cost_forecast_uses_signal_close_and_execution_uses_actual_open():
    panel = market_fixture()
    panel.opens[21, 1] = 200
    environment = MultiAssetEnvironment(panel, initial_capital=1000)
    environment.reset(20)
    environment._shares = np.array([5.0, 5.0, 0.0])
    environment._cash = 0.0
    observation = environment._observation()
    policy = ForecastAllocation(forecast_fixture(), environment)
    action = policy(observation)
    estimated_cost, _ = rebalance_trade(observation[15:-1], [0, 1, 0], environment.costs)
    opening_equity = 1500
    actual_fraction, _ = rebalance_trade([1 / 3, 2 / 3, 0], [0, 1, 0], environment.costs)
    _, _, _, _, record = environment.step(action)
    assert record["action"] == "QQQ"
    assert record["cost"] == pytest.approx(actual_fraction * opening_equity)
    assert record["cost"] != pytest.approx(estimated_cost * opening_equity)


def test_cadence_holds_units_and_preserves_a_short_final_economic_block():
    panel = market_fixture(33)
    environment = MultiAssetEnvironment(panel)
    policy = ForecastAllocation(forecast_fixture(), environment)
    history = rollout(environment, policy, 20, 30)
    assert len(history) == 11
    assert history.action.iloc[[0, 5, 10]].tolist() == ["QQQ"] * 3
    assert (history.action.drop(index=[0, 5, 10]) == "hold").all()
    assert history.valuation_date.iloc[-1] == panel.dates[-1]
    assert history.valuation_price.iloc[-1] == "open"
    eligible = np.arange(20, len(panel.dates) - 6, 5)
    assert eligible.tolist() == [20, 25]
    label_rows(panel, environment._features, eligible)


def test_study_manifest_rejects_path_escape_and_unregistered_artifacts(tmp_path):
    (tmp_path / "decision.json").write_text("{}")
    finish_study(tmp_path, {"fixed": 1})
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"]["../escape.csv"] = "unexpected"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="inside the output"):
        completed_study(tmp_path, {"fixed": 1})
    manifest["artifacts"].pop("../escape.csv")
    manifest_path.write_text(json.dumps(manifest))
    (tmp_path / "unregistered.csv").write_text("unexpected")
    with pytest.raises(ValueError, match="inventory differs"):
        completed_study(tmp_path, {"fixed": 1})


def test_study_manifest_cannot_be_replaced_after_completion(tmp_path):
    (tmp_path / "decision.json").write_text("{}")
    finish_study(tmp_path, {"fixed": 1})
    with pytest.raises(ValueError, match="cannot be replaced"):
        finish_study(tmp_path, {"fixed": 2})

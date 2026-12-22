import json

import numpy as np
import pandas as pd
import pytest
from test_environment import price_frames

from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import PortfolioCosts, align_prices

pytest.importorskip("torch")
stress = pytest.importorskip("portfolio_rl.cost_robustness")
cadence = pytest.importorskip("portfolio_rl.multiasset_cadence")
research = pytest.importorskip("portfolio_rl.multiasset_research")


@pytest.mark.parametrize("delay", [True, -1, 2, 0.5])
def test_invalid_extra_delay_is_rejected(delay):
    with pytest.raises(ValueError, match="zero or one"):
        stress.DelayedCadencePolicy(lambda observation: 0, delay=delay)


def test_zero_delay_reproduces_reference_cadence_on_own_portfolio():
    panel = align_prices(price_frames())

    def choose(observation):
        return 3 if observation[-3] < 0.5 else 2

    original = research.rollout(
        MultiAssetEnvironment(panel), cadence.CadencedPolicy(choose, 5), 20, 40
    )
    delayed = stress.DelayedCadencePolicy(choose)
    actual = research.rollout(MultiAssetEnvironment(panel), delayed, 20, 40)
    assert cadence.verify_daily_control(actual, original) == 0
    assert delayed.cancel_pending() == 0


def test_one_session_delay_preserves_decision_time_information_and_weights():
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    seen = []

    def alternating(observation):
        seen.append((environment.index, observation.copy()))
        return 2 if len(seen) == 1 else 3

    policy = stress.DelayedCadencePolicy(alternating, delay=1)
    history = research.rollout(environment, policy, 20, 27)
    assert history.action.tolist() == ["hold", "SPY", "hold", "hold", "hold", "hold", "QQQ", "hold"]
    assert [index for index, _ in seen] == [20, 25]
    assert seen[0][1][-4:].tolist() == [0, 0, 0, 1]
    assert seen[1][1][-4] == pytest.approx(1)
    assert history.equity.iloc[0] == 10000
    assert history.cost.iloc[0] == 0
    opening = environment.panel.opens[22, 0]
    assert history.shares_SPY.iloc[1] == pytest.approx((10000 - history.cost.iloc[1]) / opening)
    assert history.cost.gt(1e-8).sum() == 2


def test_pending_action_executes_at_last_permitted_signal():
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    policy = stress.DelayedCadencePolicy(lambda observation: 2, delay=1)
    history = research.rollout(environment, policy, 20, 21)
    assert history.action.tolist() == ["hold", "SPY"]
    assert history.execution_date.iloc[-1] == environment.panel.dates[22]
    assert history.valuation_date.iloc[-1] == environment.panel.dates[23]
    assert policy.cancel_pending() == 0


def test_last_signal_order_is_cancelled_instead_of_filled_early_or_after_window():
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    policy = stress.DelayedCadencePolicy(lambda observation: 2, delay=1)
    history = research.rollout(environment, policy, 20, 20)
    assert history.action.tolist() == ["hold"]
    assert history.equity.iloc[-1] == 10000
    assert history.cost.sum() == 0
    assert policy.cancel_pending() == 1
    assert policy.cancel_pending() == 0
    policy.reset()
    assert policy.signals == 0


def test_summary_uses_benchmarks_with_identical_cost_and_delay():
    rows = []
    for window in ("first", "second"):
        for cost in (0, 20):
            for delay in (0, 1):
                for strategy, growth in [
                    ("SPY_buy_hold", 0.1 - cost / 1000),
                    ("QQQ_buy_hold", 0.2 - cost / 1000),
                    ("ensemble", 0.15),
                ]:
                    rows.append(
                        {
                            "window": window,
                            "cost_bps": cost,
                            "delay_sessions": delay,
                            "strategy": strategy,
                            "seed": -1,
                            "net_log_growth": growth,
                            "observations": 100,
                            "costs": cost,
                            "turnover": 1,
                            "cancelled_terminal_orders": 0,
                        }
                    )
    frame, summary = stress.summarize_stress(pd.DataFrame(rows))
    chosen = summary.loc[(summary.strategy == "ensemble") & (summary.delay_sessions == 1)]
    assert chosen.summed_excess_log_growth_vs_spy.tolist() == pytest.approx([0.1, 0.14])
    assert chosen.summed_excess_log_growth_vs_qqq.tolist() == pytest.approx([-0.1, -0.06])
    assert np.allclose(
        chosen.annualized_relative_growth_vs_spy,
        np.expm1(chosen.summed_excess_log_growth_vs_spy * 252 / 200),
    )
    with pytest.raises(ValueError, match="matching passive"):
        stress.summarize_stress(frame.loc[frame.strategy != "SPY_buy_hold"])


class FixedQ:
    def __init__(self, action):
        self.action = action

    def q_values(self, observation):
        values = np.zeros(6)
        values[self.action] = 1
        return values

    def __call__(self, observation):
        return self.action


def miniature_study(tmp_path, monkeypatch):
    frames = price_frames()
    panel = align_prices(frames)
    window = {
        "name": "fixture",
        "train_end": str(panel.dates[25].date()),
        "start": str(panel.dates[26].date()),
        "end": str(panel.dates[-1].date()),
    }
    baseline = {
        "lookback": 20,
        "costs": {"proportional": 0.0005, "quadratic": 0.0001},
        "initial_capital": 10000,
        "assets": {},
        "data_end": window["end"],
        "frozen_models": [
            {"window": "fixture", "seed": seed, "path": str(seed)} for seed in range(3)
        ],
    }
    for name, frame in frames.items():
        path = tmp_path / f"{name}.csv"
        frame.to_csv(path, index_label="Date", float_format="%.10f")
        baseline["assets"][name] = str(path)
    panel = align_prices(
        {name: stress.load_prices(path) for name, path in baseline["assets"].items()}
    )
    protocol = {
        "name": "fixture",
        "windows": [window],
        "seeds": [0, 1, 2],
        "baseline_results": str(tmp_path / "baseline"),
        "cost_bps": [0, 5],
        "decision_delays": [0, 1],
        "quadratic": 0.0001,
        "interpretation": "Fixture only",
        "output": str(tmp_path / "output"),
    }
    choices = [FixedQ(seed + 2) for seed in range(3)]
    monkeypatch.setattr(stress, "load_policy", lambda path, environment: choices[int(path)])
    _, evaluation, start, end = research.prepare_fold(panel, window, 20)
    controls = tmp_path / "baseline/paths"
    controls.mkdir(parents=True)
    for strategy, seed, policy in [
        *(("double_dqn", seed, policy) for seed, policy in enumerate(choices)),
        ("ensemble", -1, stress.EnsemblePolicy(choices)),
    ]:
        environment = MultiAssetEnvironment(evaluation, PortfolioCosts())
        history = research.rollout(environment, cadence.CadencedPolicy(policy, 5), start, end)
        history.to_csv(
            controls / f"fixture_{strategy}_{seed}.csv", index=False, float_format="%.10f"
        )
    return protocol, baseline


def test_study_checks_controls_records_every_case_and_rejects_output_tampering(
    tmp_path, monkeypatch
):
    protocol, baseline = miniature_study(tmp_path, monkeypatch)
    monkeypatch.setattr(stress, "prepare_stress", lambda path: (protocol, baseline, {"fixture": 1}))
    stress.run("fixture.json")
    output = tmp_path / "output"
    metrics = pd.read_csv(output / "metrics.csv")
    decision = json.loads((output / "decision.json").read_text())
    assert len(metrics) == 24
    assert len(list((output / "paths").glob("*.csv"))) == 24
    assert decision["controls_verified"] == 4
    assert decision["training_updates"] == 0
    assert decision["policy_activated"] is False
    assert decision["eligible_for_promotion"] is False
    passives = metrics.loc[metrics.strategy.isin(["SPY_buy_hold", "QQQ_buy_hold"])]
    assert passives.groupby(["cost_bps", "strategy"]).total_return.nunique().max() == 1
    before = (output / "manifest.json").read_bytes()
    stress.run("fixture.json")
    assert (output / "manifest.json").read_bytes() == before
    (output / "metrics.csv").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="modified"):
        stress.run("fixture.json")


def test_failed_frozen_control_prevents_any_new_stress_output(tmp_path, monkeypatch):
    protocol, baseline = miniature_study(tmp_path, monkeypatch)
    monkeypatch.setattr(stress, "prepare_stress", lambda path: (protocol, baseline, {"fixture": 1}))
    path = tmp_path / "baseline/paths/fixture_double_dqn_0.csv"
    changed = pd.read_csv(path)
    changed.loc[0, "action"] = "cash"
    changed.to_csv(path, index=False)
    with pytest.raises(ValueError, match="differs in action"):
        stress.run("fixture.json")
    assert not (tmp_path / "output").exists()

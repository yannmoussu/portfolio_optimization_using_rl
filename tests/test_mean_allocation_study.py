import json

import numpy as np
import pandas as pd
import pytest
from test_annual_trend import market
from test_cost_robustness import FixedQ
from test_trend_study import study as study

from portfolio_rl import mean_allocations as trial


@pytest.fixture
def setup_trial(study, tmp_path, monkeypatch):
    parent_dir, baseline, parent = study
    output = tmp_path / "weights"
    protocol = json.loads(trial.PROTOCOL.read_text())
    protocol["output"] = str(output)
    monkeypatch.setattr(trial, "load_policy", lambda path, env: FixedQ(int(path) + 2))
    monkeypatch.setattr(
        trial, "prepare_study", lambda: (protocol, parent, baseline, {"fixture": True})
    )
    return output, parent_dir, baseline, protocol


def test_order_cannot_be_executed_twice_or_carried_across_resets():
    env = trial.AllocationEnvironment(market())
    env.reset(20)
    order = env.prepare_target([0.3, 0.2, 0.5])
    env.step(order)
    with pytest.raises(ValueError, match="current signal"):
        env.step(order)
    env.prepare_target([0, 0, 1])
    env.reset(20)
    with pytest.raises(ValueError, match="current signal"):
        env.step(order)


@pytest.mark.parametrize("vote", [True, -1, 6, 2.0])
def test_network_cannot_vote_for_the_execution_adapter(vote):
    env = trial.AllocationEnvironment(market())
    obs, _ = env.reset(20)
    with pytest.raises(ValueError, match="original"):
        trial.MeanAllocation(env, [lambda x: vote] * 3)(obs)


def test_parent_reproduction_precedes_candidate_outputs(setup_trial):
    output, source, _, _ = setup_trial
    path = source / "paths/fixture_20_ensemble_-1.csv.gz"
    data = pd.read_csv(path)
    data.loc[0, "action"] = "modified"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="differs in action"):
        trial.run()
    assert not output.exists()


def test_study_checks_paired_returns_and_refuses_modified_votes(setup_trial, monkeypatch):
    output, _, _, _ = setup_trial
    trial.run()
    metrics = pd.read_csv(output / "metrics.csv")
    intervals = pd.read_csv(output / "paired_intervals.csv")
    assert len(metrics) == 39
    assert len(intervals) == 18
    assert len(list((output / "paths").glob("*.csv.gz"))) == 3
    decision = json.loads((output / "decision.json").read_text())
    assert decision["verified_mean_q_controls"] == 3
    assert not decision["independent_outperformance_established"]
    assert not decision["policy_activated"]
    for row in intervals.itertuples():
        matched = metrics.loc[(metrics.cost_bps == row.cost_bps) & (metrics.seed == -1)]
        values = matched.set_index("strategy").net_log_growth
        spread = values["mean_weights"] - values[row.comparator]
        assert row.annualized_relative_growth == pytest.approx(
            np.expm1(spread * 252 / matched.observations.iloc[0])
        )
    monkeypatch.setattr(trial, "verify_parent", lambda *args: pytest.fail("unexpected replay"))
    trial.run()
    (output / "votes.csv").write_text("changed")
    with pytest.raises(ValueError, match="modified"):
        trial.run()


def test_selection_preserves_every_parent_gate_and_does_not_select_stress(setup_trial):
    _, parent, baseline, protocol = setup_trial
    archived = pd.read_csv(parent / "metrics.csv").drop(columns="excess_log_growth_vs_spy")
    archived.loc[archived.strategy == "ensemble", "strategy"] = "mean_q"
    archived["net_log_growth"] = 0.1
    archived.loc[archived.strategy == "double_dqn", "net_log_growth"] = 0.2
    archived.loc[archived.strategy == "mean_q", "net_log_growth"] = 0.3
    baseline["promotion"]["minimum_positive_windows_vs_spy"] = 1
    candidate = archived.loc[archived.strategy == "mean_q"].assign(strategy="mean_weights")
    candidate.loc[candidate.cost_bps != 5, "net_log_growth"] = 100.0
    candidate.loc[candidate.cost_bps == 5, "net_log_growth"] += 1e-12
    gates = trial.score_candidate(candidate, archived, baseline, protocol)[2]
    assert gates["positive_aggregate_excess_vs_spy"] and not gates["beats_mean_q"]
    candidate.loc[candidate.cost_bps == 5, "net_log_growth"] = 0.4
    assert all(trial.score_candidate(candidate, archived, baseline, protocol)[2].values())
    archived.loc[archived.seed == 1, "net_log_growth"] = 0.05
    assert not trial.score_candidate(candidate, archived, baseline, protocol)[2][
        "each_seed_positive_aggregate_excess_vs_spy"
    ]
    with pytest.raises(ValueError, match="matched"):
        trial.score_candidate(candidate.iloc[1:], archived, baseline, protocol)

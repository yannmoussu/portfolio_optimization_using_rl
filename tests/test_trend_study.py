import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_cost_robustness import miniature_study

pytest.importorskip("torch")
trend = pytest.importorskip("portfolio_rl.annual_trend")


@pytest.fixture
def study(tmp_path, monkeypatch):
    stress, baseline = miniature_study(tmp_path, monkeypatch)
    template = json.loads(trend.PROTOCOL.read_text())
    parent = json.loads(Path("experiments/multiasset_five_session.json").read_text())
    for key in ("references", "promotion"):
        baseline[key] = parent[key]
    baseline.update(windows=stress["windows"], seeds=stress["seeds"])
    template["policy"]["trend_sessions"] = 10
    template["uncertainty"].update(block_sessions=3, draws=30)
    output = tmp_path / "trend"
    template["output"] = str(output)
    monkeypatch.setattr(
        trend, "prepare_trial", lambda: (template, stress, baseline, {"fixture": True})
    )
    original = trend.training_leader

    def select(training, settings):
        return original(training, {**settings, "lookback": 10})

    monkeypatch.setattr(trend, "training_leader", select)
    trend.run()
    return output, baseline, template


def test_reproduction_and_immutable_archives(study, monkeypatch):
    output, _, _ = study
    metrics = pd.read_csv(output / "metrics.csv")
    intervals = pd.read_csv(output / "paired_intervals.csv")
    assert len(metrics) == 36
    assert len(intervals) == 15
    assert len(list((output / "paths").glob("*.csv.gz"))) == 36
    for bps, frame in metrics.groupby("cost_bps"):
        growth = frame.loc[frame.seed == -1].set_index("strategy").net_log_growth
        for row in intervals.loc[intervals.cost_bps == bps].itertuples():
            difference = growth["ensemble"] - growth[row.comparator]
            assert row.annualized_relative_growth == pytest.approx(
                np.expm1(difference * 252 / frame.observations.iloc[0])
            )
    decision = json.loads((output / "decision.json").read_text())
    assert decision["controls_verified"] == 4
    assert not decision["policy_activated"]
    assert not decision["independent_outperformance_established"]
    monkeypatch.setattr(trend, "frozen_controls", lambda *args: pytest.fail("unexpected replay"))
    trend.run()
    (output / metrics.path.iloc[-1]).write_bytes(b"altered")
    with pytest.raises(ValueError, match="modified"):
        trend.run()


def test_selection_rejects_an_incomplete_or_duplicate_case(study):
    output, baseline, protocol = study
    frame = pd.read_csv(output / "metrics.csv").drop(columns="excess_log_growth_vs_spy")
    for invalid in [frame.iloc[1:], pd.concat([frame.iloc[1:], frame.iloc[1:2]])]:
        with pytest.raises(ValueError, match="Missing or repeated"):
            trend.summarize_trial(invalid, baseline, protocol)


def test_promotion_separates_spy_from_incremental_value(study):
    output, baseline, protocol = study
    frame = pd.read_csv(output / "metrics.csv").drop(columns="excess_log_growth_vs_spy")
    baseline["promotion"]["minimum_positive_windows_vs_spy"] = 1
    frame["net_log_growth"] = 0.0
    frame.loc[frame.strategy == "double_dqn", "net_log_growth"] = 0.2
    frame.loc[frame.strategy == "ensemble", "net_log_growth"] = 0.3
    frame.loc[frame.strategy == "trend_cash", "net_log_growth"] = 0.3 - 1e-12
    frame.loc[frame.strategy == "QQQ_buy_hold", "net_log_growth"] = 0.4
    frame.loc[frame.cost_bps != 5, "net_log_growth"] = -0.5
    gates = trend.summarize_trial(frame, baseline, protocol)[2]
    assert gates["positive_aggregate_excess_vs_spy"] and gates["beats_reference_bot"]
    assert not gates["beats_trend_cash"]
    assert not gates["beats_each_passive_reference_in_aggregate"]
    frame.loc[(frame.strategy == "ensemble") & (frame.cost_bps == 5), "net_log_growth"] = 0.5
    assert all(trend.summarize_trial(frame, baseline, protocol)[2].values())
    frame.loc[frame.seed == 2, "net_log_growth"] = -0.1
    assert not trend.summarize_trial(frame, baseline, protocol)[2][
        "each_seed_positive_aggregate_excess_vs_spy"
    ]

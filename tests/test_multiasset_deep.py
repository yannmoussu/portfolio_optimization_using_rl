import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_environment import price_frames

from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import MarketPanel, align_prices, passive_backtest

torch = pytest.importorskip("torch")
deep = pytest.importorskip("portfolio_rl.multiasset_deep")
research = pytest.importorskip("portfolio_rl.multiasset_research")


def registered_protocol():
    return json.loads(Path("experiments/multiasset_double_dqn.json").read_text())


def test_double_dqn_uses_online_selection_target_values_and_terminal_mask():
    online, target = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    with torch.no_grad():
        online.weight.zero_()
        target.weight.zero_()
        online.bias.copy_(torch.tensor([2.0, 1.0]))
        target.bias.copy_(torch.tensor([4.0, 9.0]))
    desired = deep.double_dqn_targets(
        online, target, torch.zeros((2, 2)), torch.ones(2), torch.tensor([0.0, 1.0]), 0.5
    )
    assert desired.tolist() == pytest.approx([3.0, 1.0])
    assert not desired.requires_grad


def test_replay_wraparound_samples_only_retained_transitions():
    replay = deep.ReplayBuffer(3, 2)
    with pytest.raises(ValueError, match="empty"):
        replay.sample(1, np.random.default_rng(0))
    for index in range(5):
        replay.add(np.full(2, index), index, index + 10, np.full(2, index + 1), index == 4)
    states, actions, rewards, successors, terminals = replay.sample(200, np.random.default_rng(0))
    assert replay.size == 3
    assert set(actions.tolist()) == {2, 3, 4}
    assert torch.equal(states[:, 0], actions.float())
    assert torch.equal(successors[:, 0], actions.float() + 1)
    assert torch.equal(rewards, actions.float() + 10)
    assert torch.equal(terminals.bool(), actions == 4)


def test_fold_and_scaler_exclude_evaluation_prices():
    panel = align_prices(price_frames())
    window = {
        "train_end": str(panel.dates[44].date()),
        "start": str(panel.dates[45].date()),
        "end": str(panel.dates[-1].date()),
    }
    training, evaluation, start, end = research.prepare_fold(panel, window, 20)
    assert len(training.dates) == 45
    assert training.dates[-1] < evaluation.dates[start]
    assert evaluation.dates[end + 2] == panel.dates[-1]
    altered_opens, altered_closes = panel.opens.copy(), panel.closes.copy()
    altered_opens[45:] *= 100
    altered_closes[45:] *= 100
    altered = MarketPanel(panel.assets, panel.dates, altered_opens, altered_closes)
    other_training, _, _, _ = research.prepare_fold(altered, window, 20)
    original = deep.ObservationScaler.fit(MultiAssetEnvironment(training))
    other = deep.ObservationScaler.fit(MultiAssetEnvironment(other_training))
    assert np.array_equal(original.mean, other.mean)
    assert np.array_equal(original.scale, other.scale)
    observation = np.r_[original.mean, [0.0, 0.0, 0.0, 1.0]].astype(np.float32)
    assert np.array_equal(original.transform(observation), np.r_[np.zeros(15), [-1, -1, -1, 1]])
    with pytest.raises(ValueError, match="Training must end"):
        research.prepare_fold(panel, {**window, "train_end": window["start"]}, 20)


def test_training_is_repeatable_and_checkpoint_preserves_q_values(tmp_path):
    panel = align_prices(price_frames())
    parameters = {
        **registered_protocol()["training"],
        "updates": 4,
        "learning_starts": 8,
        "train_interval": 2,
        "episode_sessions": 5,
        "batch_size": 8,
        "replay_capacity": 32,
        "target_update_interval": 2,
    }
    environment = MultiAssetEnvironment(panel)
    first, details = deep.train_policy(environment, parameters, 7, tmp_path / "first.pt")
    second, _ = deep.train_policy(environment, parameters, 7, tmp_path / "second.pt")
    restored = deep.load_policy(tmp_path / "first.pt", environment)
    assert details["parameters"] == 5830
    assert details["updates"] == 4
    assert details["interactions"] == 14
    assert details["episodes_started"] == 3
    assert np.isfinite(details["final_huber_loss"])
    for index in range(20, 25):
        observation, _ = environment.reset(start_index=index)
        assert np.array_equal(first.q_values(observation), second.q_values(observation))
        assert np.array_equal(first.q_values(observation), restored.q_values(observation))
    reordered = MarketPanel(tuple(reversed(panel.assets)), panel.dates, panel.opens, panel.closes)
    with pytest.raises(ValueError, match="schema"):
        deep.load_policy(tmp_path / "first.pt", MultiAssetEnvironment(reordered))


def test_ensemble_uses_mean_q_values_rather_than_the_best_seed():
    class FixedPolicy:
        def __init__(self, values):
            self.values = np.array(values)

        def q_values(self, observation):
            return self.values

    policies = [FixedPolicy([1, 0]), FixedPolicy([1, 0]), FixedPolicy([0, 5])]
    assert deep.EnsemblePolicy(policies)(np.zeros(2)) == 1
    assert deep.EnsemblePolicy([FixedPolicy([1, 1])])(np.zeros(2)) == 0


@pytest.mark.parametrize(
    "name", ["SPY_buy_hold", "QQQ_buy_hold", "TLT_buy_hold", "equal_weight_monthly"]
)
def test_evaluation_references_match_the_existing_passive_accounting(name):
    panel = align_prices(price_frames())
    environment = MultiAssetEnvironment(panel)
    history = research.rollout(environment, research.reference_policy(environment, name), 20, 72)
    subset = MarketPanel(panel.assets, panel.dates[20:], panel.opens[20:], panel.closes[20:])
    weights = (
        [1 / 3] * 3
        if name == "equal_weight_monthly"
        else [float(asset == name.removesuffix("_buy_hold")) for asset in panel.assets]
    )
    reference = passive_backtest(
        subset, weights, "monthly" if name == "equal_weight_monthly" else "never"
    )
    assert history.equity.iloc[-1] == pytest.approx(reference.equity.iloc[-1])
    assert history.cost.sum() == pytest.approx(reference.cost.sum())
    metrics = research.path_metrics(history, 10000)
    assert metrics["total_return"] == pytest.approx(reference.equity.iloc[-1] / 10000 - 1)
    assert metrics["reward_sum_bps"] == pytest.approx(
        10000 * np.log(history.equity.iloc[-1] / history.benchmark_equity.iloc[-1]), abs=1e-8
    )


def test_promotion_rejects_missing_windows_and_a_losing_seed():
    protocol = registered_protocol()
    rows = []
    for window in protocol["windows"]:
        for strategy, seed in [
            *((name, -1) for name in protocol["references"]),
            *(("double_dqn", seed) for seed in protocol["seeds"]),
            ("ensemble", -1),
        ]:
            rows.append(
                {
                    "window": window["name"],
                    "strategy": strategy,
                    "seed": seed,
                    "net_log_growth": 0.3 if strategy in {"double_dqn", "ensemble"} else 0.1,
                    "observations": 500,
                    "turnover": 1.0,
                    "costs": 6.0,
                }
            )
    metrics = pd.DataFrame(rows)
    _, _, decision = research.summarize(metrics, protocol)
    assert decision["eligible_for_development_promotion"]
    assert not decision["independent_outperformance_established"]
    metrics.loc[(metrics.strategy == "double_dqn") & (metrics.seed == 2), "net_log_growth"] = 0
    _, _, decision = research.summarize(metrics, protocol)
    assert not decision["eligible_for_development_promotion"]
    assert not decision["gates"]["each_seed_positive_aggregate_excess_vs_spy"]
    with pytest.raises(ValueError, match="must appear once"):
        research.summarize(metrics.iloc[:-1], protocol)

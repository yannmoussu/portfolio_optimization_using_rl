# Research protocols and recorded outcomes

The project targets compounded net return above fully invested SPY buy-and-hold, with transaction costs and without leverage or short selling. The [method catalog](catalog.json) is the index of implementations, commands, result files, source revisions, and archive tags.

## Experiment generations

The original inventory experiment uses Q-learning, SARSA, exact value iteration, and heuristic references. It has a five-unit inventory cap, a partly invested benchmark, and per-unit cost assumptions. Its outputs are directly under `results/`; these accounting units differ from the later capital-weight experiments.

`protocol_v2.json` registers eight normalized SPY-plus-cash candidate families with six chronological validation windows and three seeds. `protocol_v3.json` adds longer-training and pooled-data Double DQN after inspecting the first validation. The compatible earlier fold results are reused. The traded portfolio remains SPY and cash; QQQ and IWM provide auxiliary training histories for the pooled variant.

`multiasset_double_dqn.json` registers one multi-asset candidate with SPY, QQQ, TLT, and cash, using four expanding-window evaluations and three seeds. `multiasset_five_session.json` reuses its twelve frozen networks and applies one fixed execution cadence. No alternative cadence or new training is selected from that comparison.

All these implementations are now on `main`. Former work branches are preserved through the archive tags recorded in the catalog.

## Accounting and observations

Capital-weight experiments start from $10,000 and use adjusted units, five basis points of proportional trading costs, a quadratic coefficient of 0.0001 on squared trade fractions, and zero cash yield. Opening prices are used for execution and accounting after a close-based decision. Features, current portfolio weights, fitted normalizers, and replay samples respect their training and signal-time boundaries.

Normalized single-asset allocation uses ten market features and a five-percentage-point rebalancing band. Its tabular model rounds next signal weights to its allocation grid; Double DQN uses continuous weights. The multi-asset environment has fifteen market features and four current portfolio weights, with hold, cash, individual-ETF, and equal-weight actions.

The net-growth reward is portfolio log growth minus SPY benchmark log growth, in basis points. It contains no variance penalty. The original v1 R3 reward retains its separate risk penalty and is not interpreted as cash profit.

## Learning and ensembles

Balanced tabular training visits state-action pairs through randomized sweeps with visit-count-based learning rates. SARSA uses a behavior continuation action; Q-learning uses a greedy continuation. The exact model is evaluated independently.

Single-asset Double DQN uses two 64-unit hidden layers and 5,318 parameters. It trains from counterfactual replay priced with training-only observations under the price-taking assumption. Standard and pooled variants use 6,000 gradient updates; the longer variant uses 24,000. The deployed stochastic-family policy takes the median allocation of three fixed seeds.

Multi-asset Double DQN uses two 64-unit hidden layers and 5,830 parameters, with 6,000 updates per seed and window. It collects epsilon-greedy experience from random contiguous training episodes and uses uniform replay with terminal masking. Its ensemble averages the three Q-value vectors at its own current observation and chooses argmax. The five-session wrapper queries this policy at signals 0, 5, 10, and so on, holding units in between. This is a declared execution heuristic around networks trained for daily control.

Individual seeds are retained in every comparison. The mean-Q ensemble does not average portfolio returns and can underperform every constituent; no best seed is substituted after evaluation.

## Commands

Install the optional neural dependency and check the complete implementation:

```sh
uv sync --locked --extra deep --no-editable
make test-deep
```

Registered normalized research entry points are:

```sh
uv run --extra deep --no-editable python -m portfolio_rl.research --help
make research-validate
make research-convergence
```

`research-validate` uses `protocol_v3.json` and `results/v3`. The convergence target uses the original synthetic control diagnostic. Validation records are incremental and tied to protocol and data checksums.

Multi-asset entry points are:

```sh
make multiasset-dqn
make multiasset-five-session
```

Matching completed multi-asset runs display the saved promotion decision. Their checksum guards reject incompatible source, protocol, data, or model revisions. Frozen cadence checkpoints are included in `models/multiasset_daily_dqn/`. Use a copied protocol with a separate output directory for an explicitly identified rerun; it remains an evaluation of previously seen periods.

## Interpretation and evaluation status

The single-asset stochastic families are ranked by the deployed ensemble's summed validation net log growth, with buy-and-hold included as a fallback. The selected pooled DQN subsequently failed its recorded 2026 comparison against SPY. That period is already observed, and its original frozen selection must not be changed. The finalization interface remains available for the original one-time protocol; rerunning the same period cannot produce an independent new test.

The multi-asset promotion screen requires positive aggregate excess against SPY, at least three winning windows, positive aggregate excess for every seed, and aggregate growth above every passive reference. The daily ensemble fails all four gates. The five-session ensemble passes the first three but remains behind QQQ, so it is ineligible for promotion under the registered screen.

All historical evaluation windows used so far have been inspected. In particular, 2022–2025 was already observed during v1. Later reuse is development evidence, not a fresh holdout. Three training seeds are not independent samples of future markets.

The locally maintained report contains the detailed numerical history and failure analysis. No learned strategy is presented as having demonstrated robust independent outperformance of the passive references.

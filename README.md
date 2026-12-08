# Portfolio Optimization Using Reinforcement Learning

A reproducible Python MVP for daily allocation to one asset. It compares Q-learning and SARSA with exact value iteration, passive allocation, price thresholds, and volatility targeting. The implementation uses NumPy and SciPy, without an RL framework.

A first multi-asset extension adds a fixed-weight passive backtest for SPY, QQQ, and TLT. It verifies capital allocation, monthly rebalancing, and transaction costs before extending the agents. See [the passive baseline workflow](data/passive_baseline.md).

## Run the project

Requirements: Python 3.13 or later, [uv](https://docs.astral.sh/uv/), and a LaTeX distribution with `latexmk` and `pdflatex` to rebuild the report.

From this directory:

```sh
uv sync --locked --no-editable
make test
make download
make run
```

`make run` performs 350,000 interactions per learner, reward variant, and seed, for seeds 0, 1, and 2. It writes results to `results/`. The saved numerical results can be inspected without downloading data or retraining.

The English LaTeX report is being prepared locally and will be added to Git only after the MVP is finalized. With that local source present, `make report` regenerates its tables and compiles the PDF. The report directory is currently excluded from Git.

The wheel installation avoids relying on editable-package path hooks. Source changes trigger a rebuild automatically through the configured uv cache keys.

For a quick end-to-end check after downloading prices:

```sh
make smoke
```

For an offline synthetic experiment or a custom training budget:

```sh
uv run --no-editable portfolio-rl synthetic --steps 350000 --seeds 0 1 2 --output tmp/synthetic
uv run --no-editable portfolio-rl run --data data/spy_adjusted.csv --steps 10000 --seeds 0 --output tmp/custom
```

Use a separate output directory for exploratory runs so the reported experiment stays intact. The small smoke budget verifies execution; it does not produce meaningful learned policies.

## What the MVP implements

- A 360-state inventory MDP with six target-inventory actions, volatility regimes, momentum, explicit costs, and two reward variants.
- Exact value iteration and policy evaluation, discounted occupancy, stationary diagnostics, and a measurement of rounding and boundary artifacts.
- Q-learning and SARSA with identical learning and exploration schedules, reproducible seeds, state-action coverage, and saved action-value tables.
- Sixteen years of adjusted daily SPY OHLCV observations, causal trailing indicators, and discretization fitted on training only.
- An empirical simulator calibrated from joint next-state/return observations in the training sample, with an explicit training-only fallback for unseen states.
- Chronological training through 2018, validation in 2019-2021, and held-out testing in 2022-2025. Split-crossing transitions are excluded.
- Close signals executed at the next adjusted opening price, opening-to-opening P&L, self-financing cash accounting, and inventory marked to market at the end.
- Reward selection using mean validation Sharpe, evaluation of every retained seed, frozen-policy cost sensitivity, and calendar-year results.

R2 is marked-to-market P&L less proportional and quadratic trading costs. R3 additionally penalizes inventory variance. Risk penalties affect the learning objective, not cash profit. No code comments or docstrings are included.

## Recorded findings

The three-seed experiment does not demonstrate profitable RL trading. On the 2022-2025 test sample, mean net P&L is approximately -$67 for Q-learning and -$236 for SARSA, compared with +$1,159 for buy and hold. The calibrated exact policy earns approximately +$896. These are results on a $10,000 account with a five-unit inventory cap; the passive benchmark is not fully invested.

The learned policies also remain below the exact synthetic optimum and the price-threshold heuristic. The report discusses incomplete learning, transaction costs, boundary-induced synthetic mean reversion, and the difference between training at a fixed reference price and replaying actual historical prices. Results are reported without changing the model after observing the test.

## Files

- `src/portfolio_rl/mdp.py`: inventory state space, rewards, sparse MDP, exact solver, grid diagnostics.
- `src/portfolio_rl/learning.py`: TD algorithms, baselines, occupancy-weighted policy diagnostics.
- `src/portfolio_rl/data.py`: data validation, provenance, causal features, splits, empirical calibration.
- `src/portfolio_rl/backtest.py`: cash, execution, P&L, and risk metrics.
- `src/portfolio_rl/multiasset.py`: passive multi-asset accounting, calendar alignment, rebalancing, and comparison to SPY buy-and-hold.
- `src/portfolio_rl/experiments.py`: fixed candidate set, seed comparisons, selection, sensitivity studies.
- `src/portfolio_rl/plots.py`: policy maps, training diagnostics, equity, and drawdown figures.
- `src/portfolio_rl/reporting.py`: tables and numerical report macros generated from saved outputs.
- `tests/`: stochastic-model, learning, causality, data-integrity, and accounting checks.
- `report/`: local English LaTeX draft and PDF, deliberately excluded from Git until finalization.
- `results/run_manifest.json`: all settings, data checksum, source, split dates, seeds, and implementation revision.
- `results/models.npz`: action-value tables and selected greedy policies, readable with `numpy.load`.
- `results/*metrics.csv`, `*summary.csv`: individual seed results and aggregates.
- `results/backtest_*.csv`: complete daily portfolio accounting for retained policies.

The detailed CSVs include conditional rewards by regime and momentum, inventory and trading statistics, annualized return and volatility, zero-risk-free Sharpe, drawdown, daily 95% loss VaR/ES, turnover, gross/net profit, and the learning reward. Synthetic confidence intervals describe variability across three training seeds, not uncertainty about future markets. Curves and annual subperiod/cost tables use the fixed first seed; aggregate tables use all three.

## Data and limitations

See [data/README.md](data/README.md) for source and adjustment conventions. The downloader uses [yfinance's adjusted OHLC setting](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html). Downloaded CSVs and their provenance sidecars remain local and are ignored by Git. Reuse the local file for identical reruns: a new download can revise historical adjustment factors. The default download command does not substitute synthetic prices when the provider fails.

The original single-asset costs are assumptions: five basis points one way plus $0.01 times squared inventory change. The passive multi-asset extension uses costs expressed as fractions of equity, documented in its workflow. Cash earns zero. Adjusted units are a total-return proxy, rather than actual share lots and dividend cash flows. The simulator is a stationary tabular approximation with limited state coverage. The agents on `main` remain single-asset; deep RL and walk-forward experiments are kept on their experiment branches. The larger reference MDP is not implemented.

The confidential project brief stays local under `docs/`, which remains ignored by Git.

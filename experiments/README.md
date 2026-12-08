# Net-return research protocol

The second experiment targets compounded net return above a fully invested SPY buy-and-hold position. Both strategies start with $10,000, use adjusted units, pay the same execution costs, and receive zero cash interest. There is no leverage or short selling. The old five-unit benchmark remains available as the v1 baseline and is not mixed with v2 results.

`protocol_v2.json` was committed before model validation. It fixes eight candidate families, three training seeds, six chronological validation windows, ten years of training before each window, costs, feature definitions, learning budgets, and the final evaluation period. The 2022-2025 period was already observed during v1 and is explicitly development data. The 2026 period is opened only after the winning family has been saved to `selection.json`.

The deployed policy for each stochastic family is the median action of its three fixed seeds. Selection ranks that deployed ensemble's compounded net growth across the validation windows. Individual seeds are also reported. Buy-and-hold is a candidate and the fallback if no alternative improves the registered validation criterion. A validation winner is not guaranteed to beat buy-and-hold in the final evaluation.

## Allocation and causality

The state uses the portfolio's stock weight at the signal close. Orders specify a target allocation for the following open. Opening prices are used for execution and accounting, and are not supplied to the decision policy. A regression test changes a future execution open and verifies that all earlier requested targets and signal weights remain identical.

Execution solves transaction costs against post-cost equity. A five-percentage-point rebalancing band avoids trades that only correct small allocation drift. Next states use the next signal close, rather than the following opening price. The tabular model rounds those next signal weights to its allocation grid; Double DQN uses their continuous values. Both methods use the same return and execution equations.

Rewards are net portfolio log returns minus market log returns, scaled to basis points. The benchmark subtraction does not change action rankings for an exogenous market return. No inventory-variance penalty is included because the primary objective is net growth. Selection itself uses realized validation wealth, including entry costs.

## Learning methods

Balanced tabular training visits every state-action pair in randomized sweeps. Learning rates decrease with the number of visits. SARSA samples its next behavior action; Q-learning uses the greedy next value. The exact model is evaluated independently as a diagnostic, not used to initialize the learners.

The optional Double DQN has two 64-unit hidden layers and 5,318 parameters. It uses train-only standardized causal features, a counterfactual experience-replay buffer, an independent target network, online-network action selection, Huber loss, gradient clipping, and fixed training budgets. Counterfactual trades are legitimate here because the price-taking model assumes that small orders do not change subsequent prices. Only training dates enter replay. The recorded CPU is the default; `PORTFOLIO_RL_DEVICE=cuda` enables an available CUDA device for a separately identified run.

## Commands

```sh
uv run --no-editable portfolio-rl download --start 1993-01-01 --end 2026-12-08 --output data/spy_extended.csv
uv sync --locked --extra deep --no-editable
uv run --extra deep --no-editable python -m portfolio_rl.research convergence
uv run --extra deep --no-editable python -m portfolio_rl.research validate
uv run --extra deep --no-editable python -m portfolio_rl.research finalize
```

Validation writes per-fold records incrementally, allowing interrupted runs to resume. Outputs are tied to the protocol and data checksums. Finalization refuses incomplete comparisons or changes to a previously frozen winner, and refuses to rerun an already evaluated final period. Reproducing the final period should use a separate output directory and the same frozen selection, rather than choosing a new model from its results.

## Free data sources

- [Yahoo Finance SPY history](https://finance.yahoo.com/quote/SPY/history/), accessed with [yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html): the current adjusted daily history has been extended from 2010 back to 1993. Downloaded data and provenance sidecars remain local; result manifests store their checksums.
- [Stooq historical downloads](https://stooq.com/q/d/?s=spy.us): a second source of daily OHLC histories. Access may require browser verification. Check the dividend/split adjustment convention and reconcile overlapping dates before using it as a replacement source.
- [FRED DTB3](https://fred.stlouisfed.org/series/DTB3): daily three-month Treasury bill discount-rate observations. This could support a cash-yield extension, but an annual discount quote is not itself a daily total return. Use publication lags or [ALFRED vintages](https://alfred.stlouisfed.org/) when incorporating macroeconomic observations into historical decisions.

More interactions resample the available history; they do not create additional independent market observations. Broader assets or intraday data should be a separately registered experiment rather than a response to an unfavorable final evaluation.

Reference for the neural implementation: [PyTorch DQN tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning) and [Double Q-learning paper](https://arxiv.org/abs/1509.06461).

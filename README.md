# Portfolio Optimization Using Reinforcement Learning

A reproducible Python MVP comparing tabular Q-learning and SARSA with exact value iteration, simple allocation policies, and a chronological SPY backtest.

## Setup

Install Python 3.13 and [uv](https://docs.astral.sh/uv/), then run:

```sh
uv sync --locked
```

The project brief remains local under `docs/` because it is confidential. Code contains no comments or docstrings.

## Implementation plan

1. Package and reproducible environment.
2. Synthetic inventory MDP, reward functions, exact solution, and grid diagnostics.
3. Q-learning, SARSA, multi-seed comparisons, and policy diagnostics.
4. Real adjusted prices, train-only calibration, and delayed-execution backtesting.
5. Generated results and an English LaTeX report.

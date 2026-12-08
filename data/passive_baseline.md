# Passive multi-asset baseline

This step adds portfolio accounting for several assets. It does not train or modify an RL agent. The fixed allocation is one third SPY, one third QQQ, and one third TLT, starting with $10,000. These weights are specified before running the comparison and are not optimized on its results.

SPY provides broad US large-cap equity exposure. [QQQ tracks the Nasdaq-100](https://www.invesco.com/qqq-etf/en/about.html), while [TLT holds US Treasury bonds with maturities above twenty years](https://www.ishares.com/us/products/239454/ishares-20-year-treasury-bond-etf). SPY and QQQ have overlapping equity exposures. Any uninvested balance is a separate cash position with zero interest.

## Reproduce the comparison

Reuse the existing SPY and QQQ files if available. On a fresh checkout, download the three adjusted OHLCV histories:

```sh
uv sync --locked --no-editable
uv run --no-editable portfolio-rl download --ticker SPY --start 2004-01-01 --end 2026-01-01 --output data/spy_extended.csv
uv run --no-editable portfolio-rl download --ticker QQQ --start 2004-01-01 --end 2026-01-01 --output data/qqq_extended.csv
uv run --no-editable portfolio-rl download --ticker TLT --start 2004-01-01 --end 2026-01-01 --output data/tlt_adjusted.csv
make passive
```

The fixed comparison period is 2022-2025. It is an accounting and descriptive baseline, not a fresh out-of-sample evaluation or evidence that these weights are optimal. The actual first execution and final valuation dates are recorded in the output manifest.

The general command accepts target weights in the same order as the asset arguments. Their sum may be below one, leaving cash, but may not exceed one:

```sh
uv run --no-editable portfolio-rl passive --asset SPY=data/spy_extended.csv --asset QQQ=data/qqq_extended.csv --asset TLT=data/tlt_adjusted.csv --weights 0.4 0.3 0.2 --output tmp/passive_with_cash
```

`--rebalance never` buys the initial allocation and holds its units. The default `--rebalance monthly` returns to the fixed target weights at entry and at the first available execution opening of each month. The SPY benchmark buys once and holds, with the same starting capital, execution dates, cost formula, and final valuation.

## Accounting conventions

- The schedule and target weights are fixed in advance. The signal is dated at a close, trading occurs at the next adjusted open, and positions are valued at the following adjusted open.
- Target asset values are computed against equity remaining after transaction costs. Holdings and cash reconcile to portfolio equity on every row.
- The proportional fee is five basis points of each absolute traded asset notional. Selling one ETF to buy another charges both legs, even when their net notional is near zero.
- The quadratic cost fraction is `0.0001` times the sum of squared asset trade fractions. Both cost terms are multiplied by equity before trading. The cost equation is solved for post-cost target weights.
- Weights and positions are nonnegative, their total asset exposure is at most 100%, and cash cannot be borrowed. Fractional adjusted units are allowed. Terminal holdings remain marked to market.
- Inputs must share the same dividend/split adjustment convention. Data are limited to common coverage. Missing sessions within that coverage cause an error; prices are neither filled nor silently dropped.

## Outputs and checks

`results/passive_baseline/portfolio.csv` and `benchmark.csv` record daily equity, cash, costs, unit trades, holdings, and weights for each asset. `summary.csv` compares cumulative net returns and descriptive risk/cost metrics. `manifest.json` records weights, assumptions, effective dates, source checksums, and the backtest module checksum. Raw market data remain excluded from Git.

For the recorded 2022-2025 example, the fixed portfolio returns 20.73% net, with $9.59 in costs, against 51.49% and $6.00 for SPY buy-and-hold. Its maximum drawdown is 30.82%, against 26.33% for SPY. This fixed passive allocation therefore underperforms the benchmark over this period; it establishes a reproducible reference for the next implementation step.

The tests cover analytical buy-and-hold P&L, weight drift, monthly rebalancing, costs on both trade legs, cash accounting, rejection of leverage and missing sessions, and identical benchmark dates. Run them with `make test`.

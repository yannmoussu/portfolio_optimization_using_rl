# Passive multi-asset baseline

This step adds portfolio accounting for several assets. It does not train or modify an RL agent. The fixed allocation is one third SPY, one third QQQ, and one third TLT, starting with $10,000. These weights are specified before running the comparison and are not optimized on its results.

SPY provides broad US large-cap equity exposure. [QQQ tracks the Nasdaq-100](https://www.invesco.com/qqq-etf/en/about.html), while [TLT holds US Treasury bonds with maturities above twenty years](https://www.ishares.com/us/products/239454/ishares-20-year-treasury-bond-etf). SPY and QQQ have overlapping equity exposures. Any uninvested balance is a separate cash position with zero interest.

## Preserve and restore the registered snapshots

The neural protocols require the exact local CSV bytes recorded in their input checksums. The registered SPY and TLT histories begin before 2004. A new provider download, even with matching dates, may revise retrospective adjustments and cannot replace these frozen inputs.

Create an archive from the existing local CSV files and their provenance sidecars:

```sh
uv run --no-editable python -m portfolio_rl.snapshots create --archive tmp/snapshots/market-data.tar.gz
```

The archive contains a size and SHA-256 inventory, every CSV and its sidecar. Creation rejects an existing archive, modified provenance, and symbolic links. Keep the archive in an authorized backup location outside Git. It is not uploaded or redistributed by this command.

After obtaining that exact archive, restore into a fresh checkout or an empty directory:

```sh
uv run --no-editable python -m portfolio_rl.snapshots restore --archive /path/to/market-data.tar.gz --destination .
```

Restoration verifies every archive member and checksum before writing any data. It refuses to overwrite a CSV or sidecar. Unsupported paths, links, duplicate entries and incomplete inventories are rejected. The original filenames and bytes are retained, so the registered protocol input checksums remain applicable. Once restored, `make passive` and the registered multi-asset commands can use the frozen files.

## Run a separate demonstration

For a new download, use distinct demonstration filenames and an output directory under `tmp/`. The safe downloader rejects an existing CSV or sidecar before contacting the provider:

```sh
uv sync --locked --no-editable
uv run --no-editable python -m portfolio_rl.snapshots download --ticker SPY --start 2004-01-01 --end 2026-01-01 --output data/demo_spy.csv
uv run --no-editable python -m portfolio_rl.snapshots download --ticker QQQ --start 2004-01-01 --end 2026-01-01 --output data/demo_qqq.csv
uv run --no-editable python -m portfolio_rl.snapshots download --ticker TLT --start 2004-01-01 --end 2026-01-01 --output data/demo_tlt.csv
uv run --no-editable portfolio-rl passive --asset SPY=data/demo_spy.csv --asset QQQ=data/demo_qqq.csv --asset TLT=data/demo_tlt.csv --output tmp/passive-demo
```

The fixed comparison period is 2022-2025. This demonstration is an accounting and descriptive baseline, not a fresh out-of-sample evaluation, an exact replay of registered inputs, or evidence that these weights are optimal. The actual first execution and final valuation dates are recorded in the output manifest. Provider revisions can change the demonstration's results.

The general command accepts target weights in the same order as the asset arguments. Their sum may be below one, leaving cash, but may not exceed one:

```sh
uv run --no-editable portfolio-rl passive --asset SPY=data/demo_spy.csv --asset QQQ=data/demo_qqq.csv --asset TLT=data/demo_tlt.csv --weights 0.4 0.3 0.2 --output tmp/passive_with_cash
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

Within the selected output directory, `portfolio.csv` and `benchmark.csv` record daily equity, cash, costs, unit trades, holdings, and weights for each asset. `summary.csv` compares cumulative net returns and descriptive risk/cost metrics. `manifest.json` records weights, assumptions, effective dates, source checksums, and the backtest module checksum. Raw market data remain excluded from Git. The original evidence remains under `results/passive_baseline/`; the commands above write new demonstration outputs separately.

For the recorded 2022-2025 example, the fixed portfolio returns 20.73% net, with $9.59 in costs, against 51.49% and $6.00 for SPY buy-and-hold. Its maximum drawdown is 30.82%, against 26.33% for SPY. This fixed passive allocation therefore underperforms the benchmark over this period; it establishes a reproducible reference for the next implementation step.

The tests cover analytical buy-and-hold P&L, weight drift, monthly rebalancing, costs on both trade legs, cash accounting, rejection of leverage and missing sessions, and identical benchmark dates. Run them with `make test`.

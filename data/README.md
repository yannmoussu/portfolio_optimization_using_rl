# Historical data

The default instrument is SPY, a liquid US equity ETF. Download the fixed period 2010-01-01 inclusive to 2026-01-01 exclusive with:

```sh
uv run portfolio-rl download
```

The command writes `spy_adjusted.csv` and a JSON provenance file containing the source, adjustment setting, retrieval timestamp, date range, observation count, and SHA-256 checksum. Input columns are `Date,Open,High,Low,Close,Volume`; column order is immaterial. All OHLC prices must share the same dividend and split adjustment convention.

Data are obtained from [Yahoo Finance](https://finance.yahoo.com/quote/SPY/history/) through [yfinance](https://github.com/ranaroussi/yfinance), with `auto_adjust=True`. The downloader rejects missing, nonpositive, unordered, duplicate, or inconsistent prices rather than filling them. Non-trading days have no rows. This is a retrospective adjusted-price total-return proxy, not a reconstruction of actual share lots and dividend cash flows.

Downloaded market data remain local and are excluded from Git. Yahoo data are intended for personal use; consult the provider's terms before redistributing them. Results include the input checksum, so reruns can distinguish data revisions from code changes. Reuse the local CSV for identical reruns; downloading again can change adjustment factors and history.

The fixed splits are training through 2018, validation in 2019-2021, and testing in 2022-2025. Only transitions whose exit belongs to their split are used; boundary transitions are purged. Features and quantile boundaries are fitted on training observations only. Signals observed at a daily close execute at the next adjusted opening price and earn the following opening-to-opening movement.

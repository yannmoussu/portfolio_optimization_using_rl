# Historical data

Downloaded prices and provenance sidecars remain local and are ignored by Git. All datasets use adjusted OHLC prices from Yahoo Finance through yfinance with `auto_adjust=True`. These are retrospective total-return proxies, rather than actual share lots, dividend cash flows, or point-in-time data vintages.

## Dataset generations

The original inventory experiment uses daily SPY observations from 4 January 2010 through 31 December 2025, stored in `spy_adjusted.csv`. Download that fixed period with:

```sh
make download
```

The later research uses `spy_extended.csv`, with 8,522 observations from 29 January 1993 through 7 December 2026. Auxiliary histories in `qqq_extended.csv` and `iwm_extended.csv` end on 31 December 2025 and are used by the pooled-data SPY allocation experiment. Its traded account still contains only SPY and cash.

The multi-asset work uses SPY, QQQ, and `tlt_adjusted.csv`, capped at 31 December 2025. Common coverage begins on 30 July 2002 because of the TLT history. The same SPY and QQQ files are reused; 2026 SPY rows do not enter the multi-asset experiments. See the [passive-baseline workflow](passive_baseline.md) for download commands and adjustment conventions.

## Provenance and validation

Each download writes a JSON sidecar recording source, retrieval time, date bounds, adjustment setting, observation count, and SHA-256 checksum. CSV columns are `Date,Open,High,Low,Close,Volume`; their order is immaterial. Loading rejects missing, nonpositive, unordered, duplicate, or inconsistent prices rather than filling them. Non-trading days have no rows. Multi-asset alignment requires identical calendars over the common coverage.

Reuse the recorded local files for identical reruns. Provider revisions or a new download can change historical adjustment factors, so date bounds alone do not guarantee an identical dataset. Experiment manifests retain the input checksums and refuse incompatible reuse.

## Chronology

The original v1 split trains through 2018, validates in 2019–2021, and evaluates in 2022–2025. That last period is now observed development evidence for subsequent research. Normalized SPY allocation uses six walk-forward validation windows, each preceded by ten training years, and has already evaluated its registered 2026 final period.

Multi-asset windows are 2012–2015, 2016–2018, 2019–2021, and 2022–2025. Each fit uses only earlier common history. Feature warmup may precede the evaluation window; training transitions and their final valuation prices remain before it. All these windows are already observed development data.

Features and fitted transformations use training or signal-close information only. Decisions execute at the next adjusted opening. The multi-asset environment uses close-to-close interior rewards and the passive reference's final opening mark at termination. These valuation conventions are explicit in the manifests and environment specification.

Data origin: [Yahoo Finance](https://finance.yahoo.com/quote/SPY/history/) through [yfinance](https://github.com/ranaroussi/yfinance). Raw market files are not redistributed in this repository.

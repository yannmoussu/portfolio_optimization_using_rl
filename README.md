# Portfolio Optimization Using Reinforcement Learning

A reproducible research MVP for portfolio allocation using tabular and deep reinforcement learning. The objective is to beat fully invested SPY buy-and-hold in compounded net return, with transaction costs, no leverage, and no short selling. The current multi-asset universe is SPY, QQQ, TLT, and cash.

## Current checkpoint

At the close of the 9 December 2026 session, all tested implementations are available on `main`, and the complete suite passes 63 tests with the optional PyTorch dependency. No RL candidate has passed its full registered promotion screen.

The first multi-asset Double DQN ensemble earns 36.07% net over the 2022–2025 development window. Applying a fixed five-session execution cadence to the same frozen networks increases that return to 47.42%, compared with 51.49% for SPY and 57.89% for QQQ. Recorded ensemble fees fall from approximately $378 to $193 on a $10,000 starting account. This cadence is an explicit execution heuristic around the learned policy.

Across four chronological development windows, the five-session ensemble beats SPY in three windows and has +1.27% annualized relative wealth growth against SPY. It still trails QQQ in aggregate and fails the passive-reference promotion gate. These are already-observed development results, not independent evidence of future outperformance. The 2026 period used by the earlier single-asset research has also already been evaluated.

The initial five-unit inventory experiment remains available as the v1 reference. Its partly invested benchmark and cost units differ from the later capital-weight experiments, so its dollar profits should not be compared directly with the multi-asset returns.

## Setup and checks

Use Python 3.13 or later and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked --extra deep --no-editable
make test-deep
```

PyTorch is optional. `uv sync --locked --no-editable` and `make test` support the non-neural implementation; neural tests are skipped when PyTorch is unavailable. The wheel installation avoids editable-package path hooks, and source changes trigger a rebuild through the uv cache settings.

Saved CSV results can be inspected without downloading data or training. See the [method catalog](experiments/catalog.json) for implementations, protocols, commands, results, and archived source revisions.

## Experiment workflows

The [research guide](experiments/README.md) distinguishes the original inventory experiment, normalized SPY allocation, and multi-asset experiments.

For the original inventory experiment:

```sh
make download
uv run --no-editable portfolio-rl run --data data/spy_adjusted.csv --steps 350000 --seeds 0 1 2 --output tmp/inventory-rerun
```

The download creates the original 2010–2025 SPY dataset. The run command writes to a separate directory so recorded results remain intact. A small end-to-end execution check is available through `make smoke`; its training budget does not produce meaningful policies.

For passive multi-asset references and the causal environment, follow the [data workflow](data/passive_baseline.md), then use:

```sh
make environment-check
```

This checks four passive references over 1,001 transitions each using the recorded input data and execution conventions.

For the registered multi-asset comparisons:

```sh
make multiasset-dqn
make multiasset-five-session
```

These commands require the exact local inputs recorded in their manifests. Completed matching runs display their saved decisions. The five-session comparison includes twelve frozen daily DQN checkpoints and requires no new training. Changed protocol, source, model, or input checksums are rejected rather than silently replacing incompatible results. A separate research run needs a protocol copy with its own output path and an honest description of reused evaluation periods.

## Methods and files

- `mdp.py`, `learning.py`, `backtest.py`, and `experiments.py`: inventory Q-learning, SARSA, exact value iteration, heuristic policies, and v1 evaluation.
- `allocation.py`, `balanced.py`, `features.py`, and `research.py`: capital-weight allocation, balanced TD learning, causal multi-horizon features, and chronological research protocols.
- `deep.py`: standard, longer-training, and pooled-data single-asset Double DQN, with variants configured by the research driver.
- `multiasset.py` and `environment.py`: aligned price panels, self-financing allocation, passive references, and a 19-observation, six-action multi-asset environment.
- `multiasset_deep.py` and `multiasset_research.py`: seeded online Double DQN training, replay, train-only normalization, and mean-Q ensemble evaluation.
- `multiasset_cadence.py`: the fixed five-session execution wrapper and paired comparison with the frozen daily models.
- `experiments/`: registered protocols and the method catalog.
- `results/`: initial results, normalized-allocation validation, passive references, and multi-asset comparisons, with all retained seeds and failed promotion decisions.
- `models/multiasset_daily_dqn/`: the twelve frozen checkpoints used by the cadence comparison.
- `tests/`: model, learning, causality, provenance, checkpoint, and accounting checks.

Python modules are under `src/portfolio_rl/`. Code contains no comments or docstrings.

## Git workflow

`main` is the single permanent branch and contains tested code and recorded research outcomes. Work proceeds on one short-lived `experiment/`, `feature/`, or `chore/` branch at a time, starting from `main`. Completed changes are tested, merged, and their work branches removed. Meaningful experiment checkpoints are retained with tags.

The former `dev` and method branches have been archived under `archive/` tags. Their exact revisions are listed in the [catalog](experiments/catalog.json). Software integration and strategy selection are separate: keeping an unsuccessful method reproducible does not activate it as the trading policy. The final strategy still needs an explicit, evidence-backed selection.

## Data, accounting, and limitations

See [data/README.md](data/README.md) for dataset scope and provenance. Downloaded adjusted OHLCV files and their JSON sidecars remain local and ignored by Git. Reuse the recorded files for identical comparisons: a fresh provider download can revise historical adjustment factors.

Decisions use information available at the signal close and execute at the following adjusted open. In the multi-asset environment, interior rewards use the next close and the terminal mark uses the final opening shared with the passive reference. Multi-asset costs are five basis points of traded notional plus a quadratic coefficient of 0.0001 on squared trade fractions. Both legs are charged when switching assets. Cash earns zero, and adjusted fractional units are a total-return proxy rather than a reconstruction of actual share lots and dividend cash flows.

Chronological splits and train-only transformations prevent direct future-price leakage. Repeated training does not create independent market observations. Three seeds measure training variability on the same history, and already-inspected windows cannot become new untouched tests.

## Local report

The English LaTeX report, authored by Yann MOUSSU, is updated after each completed step. At this checkpoint it has 24 pages covering the construction, unsuccessful methods, implementation checks, results, and workflow changes. Its sources, evidence snapshots, and PDF remain local under the ignored `report/` directory until project finalization.

With the local source and a LaTeX distribution providing `latexmk` and `pdflatex`, use `make report` to regenerate the original tables and compile the document. Additional research tables and figures are maintained with the local report helpers.

The confidential project brief remains local under the ignored `docs/` directory. Local Markdown work notes are kept under the ignored `tmp/notes/` directory. README updates are made at the declared end of a work session.

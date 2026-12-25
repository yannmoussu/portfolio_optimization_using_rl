.PHONY: setup test test-deep download run smoke report passive environment-check \
	multiasset-dqn multiasset-five-session multiasset-majority-vote multiasset-interval-training \
	multiasset-reward-scaling multiasset-long-training multiasset-counterfactual \
	research-validate research-convergence

setup:
	uv sync --locked --no-editable

test:
	uv run --no-editable ruff check src tests scripts
	uv run --no-editable ruff format --check src tests scripts
	uv run --no-editable pytest -q

test-deep:
	uv run --extra deep --no-editable ruff check src tests scripts
	uv run --extra deep --no-editable ruff format --check src tests scripts
	uv run --extra deep --no-editable pytest -q

research-validate:
	uv run --extra deep --no-editable python -m portfolio_rl.research validate --protocol experiments/protocol_v3.json --output results/v3

research-convergence:
	uv run --no-editable python -m portfolio_rl.research convergence

download:
	uv run --no-editable portfolio-rl download

run:
	uv run --no-editable portfolio-rl run --output tmp/inventory-run

passive:
	uv run --no-editable portfolio-rl passive --asset SPY=data/spy_extended.csv --asset QQQ=data/qqq_extended.csv --asset TLT=data/tlt_adjusted.csv

environment-check:
	uv run --no-editable python scripts/check_multiasset_environment.py

multiasset-dqn: verify-results
	uv run --extra deep --no-editable python -m portfolio_rl.multiasset_research

multiasset-five-session: verify-results
	uv run --extra deep --no-editable python -m portfolio_rl.multiasset_cadence

multiasset-majority-vote: verify-results
	uv run --extra deep --no-editable python -m portfolio_rl.multiasset_voting

multiasset-interval-training: verify-results
	uv run --extra deep --no-editable python -m portfolio_rl.multiasset_interval_research

multiasset-reward-scaling: verify-results
	uv run --extra deep --no-editable python -m portfolio_rl.multiasset_reward_research

multiasset-long-training: verify-results
	uv run --extra deep --no-editable python -m portfolio_rl.multiasset_long_research

multiasset-counterfactual: verify-results
	uv run --extra deep --no-editable python -m portfolio_rl.multiasset_counterfactual_research

smoke:
	uv run --no-editable portfolio-rl run --steps 100 --seeds 0 --output tmp/smoke

report:
	@test -f report/report.tex || { echo "The report source remains local until project finalization."; exit 1; }
	uv run --no-editable python -m portfolio_rl.reporting
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex

.PHONY: verify-results snapshot reserve-validation signal-diagnostic cost-stress

verify-results:
	uv run --no-editable python -m portfolio_rl.integrity verify --inputs

snapshot:
	uv run --no-editable python -m portfolio_rl.snapshots create --archive tmp/snapshots/market-data.tar.gz

reserve-validation:
	uv run --no-editable python -m portfolio_rl.future_validation reserve

signal-diagnostic: verify-results
	uv run --extra deep --no-editable python -m portfolio_rl.signal_research

cost-stress: verify-results
	uv run --extra deep --no-editable python -m portfolio_rl.cost_robustness

.PHONY: annual-trend
annual-trend: verify-results
	uv run --extra deep --no-editable python -m portfolio_rl.annual_trend

.PHONY: mean-allocations
mean-allocations: verify-results
	uv run --extra deep --no-editable python -m portfolio_rl.mean_allocations

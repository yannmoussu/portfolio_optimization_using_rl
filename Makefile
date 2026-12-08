.PHONY: setup test test-deep download run smoke report research-validate research-convergence

setup:
	uv sync --locked --no-editable

test:
	uv run --no-editable ruff check src tests
	uv run --no-editable ruff format --check src tests
	uv run --no-editable pytest -q

test-deep:
	uv run --extra deep --no-editable ruff check src tests
	uv run --extra deep --no-editable ruff format --check src tests
	uv run --extra deep --no-editable pytest -q

research-validate:
	uv run --extra deep --no-editable python -m portfolio_rl.research validate --protocol experiments/protocol_v3.json --output results/v3

research-convergence:
	uv run --no-editable python -m portfolio_rl.research convergence

download:
	uv run --no-editable portfolio-rl download

run:
	uv run --no-editable portfolio-rl run

smoke:
	uv run --no-editable portfolio-rl run --steps 100 --seeds 0 --output tmp/smoke

report:
	@test -f report/report.tex || { echo "The report source remains local until project finalization."; exit 1; }
	uv run --no-editable python -m portfolio_rl.reporting
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex

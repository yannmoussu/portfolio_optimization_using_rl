.PHONY: setup test download run smoke report

setup:
	uv sync --locked

test:
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run pytest -q

download:
	uv run portfolio-rl download

run:
	uv run portfolio-rl run

smoke:
	uv run portfolio-rl run --steps 100 --seeds 0 --output tmp/smoke

report:
	uv run python -m portfolio_rl.reporting
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex

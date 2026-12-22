import argparse
from pathlib import Path

from portfolio_rl.experiments import run_experiments
from portfolio_rl.multiasset import PortfolioCosts, run_passive_comparison
from portfolio_rl.snapshots import safe_download as download_prices


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Value must be positive")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reproducible tabular portfolio RL experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download adjusted Yahoo Finance OHLCV prices")
    download.add_argument("--ticker", default="SPY")
    download.add_argument("--start", default="2010-01-01")
    download.add_argument("--end", default="2026-01-01")
    download.add_argument("--output", type=Path, default=Path("data/spy_adjusted.csv"))
    passive = commands.add_parser(
        "passive", help="Compare a fixed multi-asset portfolio to buy-and-hold"
    )
    passive.add_argument("--asset", action="append", required=True, metavar="TICKER=CSV")
    passive.add_argument("--weights", type=float, nargs="+")
    passive.add_argument("--rebalance", choices=["monthly", "never"], default="monthly")
    passive.add_argument("--benchmark", default="SPY")
    passive.add_argument("--start", default="2022-01-01")
    passive.add_argument("--end", default="2025-12-31")
    passive.add_argument("--initial-capital", type=float, default=10000)
    passive.add_argument("--cost-bps", type=float, default=5)
    passive.add_argument("--quadratic-cost", type=float, default=0.0001)
    passive.add_argument("--output", type=Path, default=Path("results/passive_baseline"))
    for name in ("synthetic", "run"):
        command = commands.add_parser(
            name,
            help="Run synthetic experiments"
            if name == "synthetic"
            else "Run synthetic and historical experiments",
        )
        command.add_argument("--steps", type=positive_integer, default=350000)
        command.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
        command.add_argument("--output", type=Path, default=Path("tmp/inventory-run"))
        if name == "run":
            command.add_argument("--data", type=Path, default=Path("data/spy_adjusted.csv"))
    args = parser.parse_args(argv)
    if args.command == "download":
        try:
            prices = download_prices(args.output, args.ticker, args.start, args.end)
        except (ValueError, FileExistsError) as error:
            parser.error(str(error))
        print(f"Saved {len(prices)} adjusted observations to {args.output}")
        return
    if args.command == "passive":
        paths = {}
        for specification in args.asset:
            name, separator, path = specification.partition("=")
            if not separator or not name.strip() or not path or name.strip().upper() in paths:
                parser.error("Use distinct --asset TICKER=CSV arguments")
            paths[name.strip().upper()] = Path(path)
        try:
            summary = run_passive_comparison(
                paths,
                args.output,
                args.start,
                args.end,
                args.weights,
                args.rebalance,
                args.initial_capital,
                PortfolioCosts(args.cost_bps / 10000, args.quadratic_cost),
                args.benchmark.upper(),
            )
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
        for _, row in summary.iterrows():
            print(f"{row.strategy}: net return {row.total_return:.2%}; costs ${row.costs:.2f}")
        print(f"Saved passive comparison to {args.output}")
        return
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Seeds must be distinct nonnegative integers")
    data = args.data if args.command == "run" else None
    if data is not None and not data.exists():
        parser.error("Price data not found. Run portfolio-rl download first.")
    try:
        run_experiments(args.output, data, args.steps, tuple(args.seeds))
    except ValueError as error:
        parser.error(str(error))
    print(f"Saved results and provenance to {args.output}")


if __name__ == "__main__":
    main()

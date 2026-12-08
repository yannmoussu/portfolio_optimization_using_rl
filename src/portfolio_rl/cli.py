import argparse
from pathlib import Path

from portfolio_rl.data import download_prices
from portfolio_rl.experiments import run_experiments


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
    for name in ("synthetic", "run"):
        command = commands.add_parser(
            name,
            help="Run synthetic experiments"
            if name == "synthetic"
            else "Run synthetic and historical experiments",
        )
        command.add_argument("--steps", type=positive_integer, default=350000)
        command.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
        command.add_argument("--output", type=Path, default=Path("results"))
        if name == "run":
            command.add_argument("--data", type=Path, default=Path("data/spy_adjusted.csv"))
    args = parser.parse_args(argv)
    if args.command == "download":
        prices = download_prices(args.output, args.ticker, args.start, args.end)
        print(f"Saved {len(prices)} adjusted observations to {args.output}")
        return
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Seeds must be distinct nonnegative integers")
    data = args.data if args.command == "run" else None
    if data is not None and not data.exists():
        parser.error("Price data not found. Run portfolio-rl download first.")
    run_experiments(args.output, data, args.steps, tuple(args.seeds))
    print(f"Saved results and provenance to {args.output}")


if __name__ == "__main__":
    main()

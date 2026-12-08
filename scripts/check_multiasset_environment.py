import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_rl.data import file_hash, load_prices
from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import PortfolioCosts, align_prices


def check_environment(price_paths, reference, output):
    reference, output = Path(reference), Path(output)
    manifest = json.loads((reference / "manifest.json").read_text())
    if set(price_paths) != set(manifest["assets"]):
        raise ValueError("Asset universe must match the recorded passive references")
    for name, path in price_paths.items():
        if file_hash(path) != manifest["inputs"][name]["sha256"]:
            raise ValueError(f"Input checksum differs from the recorded {name} reference")
    prices = {name: load_prices(price_paths[name]) for name in manifest["assets"]}
    panel = align_prices(prices, end=manifest["last_valuation"])
    start = panel.dates.get_loc(pd.Timestamp(manifest["first_signal"]))
    end = panel.dates.get_loc(pd.Timestamp(manifest["last_valuation"])) - 2
    environment = MultiAssetEnvironment(
        panel,
        PortfolioCosts(**manifest["costs"]),
        manifest["initial_capital"],
        benchmark=manifest["benchmark"],
    )
    rows = []
    for name, strategy in manifest["strategies"].items():
        weights = np.array(strategy["weights"])
        if np.allclose(weights, 1 / len(panel.assets)):
            action = environment.actions.index("equal_weight")
        elif np.count_nonzero(weights) == 1 and np.isclose(weights.sum(), 1):
            action = environment.actions.index(panel.assets[int(weights.argmax())])
        else:
            raise ValueError("Recorded weights are outside the environment's fixed action menu")
        environment.reset(start_index=start, end_index=end)
        previous_month = None
        while True:
            month = panel.dates[environment.index + 1].to_period("M")
            trade = previous_month is None or (
                strategy["rebalance"] == "monthly" and previous_month != month
            )
            _, _, terminated, _, _ = environment.step(action if trade else 0)
            previous_month = month
            if terminated:
                break
        history = environment.history
        expected = pd.read_csv(reference / strategy["file"])
        for asset in panel.assets:
            np.testing.assert_allclose(
                history[f"shares_{asset}"], expected[f"shares_{asset}"], rtol=0, atol=1e-8
            )
        np.testing.assert_allclose(history.cost, expected.cost, rtol=0, atol=1e-8)
        np.testing.assert_allclose(history.cash, expected.cash, rtol=0, atol=1e-8)
        np.testing.assert_allclose(
            history.equity.iloc[-1], expected.equity.iloc[-1], rtol=0, atol=1e-8
        )
        np.testing.assert_allclose(
            history.reward.sum(),
            environment.reward_scale
            * np.log(history.equity.iloc[-1] / history.benchmark_equity.iloc[-1]),
            rtol=0,
            atol=1e-8,
        )
        rows.append(
            {
                "strategy": name,
                "transitions": len(history),
                "final_equity": float(history.equity.iloc[-1]),
                "reference_equity": float(expected.equity.iloc[-1]),
                "equity_difference": float(history.equity.iloc[-1] - expected.equity.iloc[-1]),
                "costs": float(history.cost.sum()),
                "reference_costs": float(expected.cost.sum()),
                "reward_sum_bps": float(history.reward.sum()),
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "reference_checks.csv", index=False)
    specification = environment.specification()
    specification.update(
        {
            "validation": "Passive accounting equivalence only; no learned policy evaluated",
            "first_signal": manifest["first_signal"],
            "last_valuation": manifest["last_valuation"],
            "source_sha256": {
                "environment.py": file_hash(
                    Path(__file__).parents[1] / "src/portfolio_rl/environment.py"
                ),
                "multiasset.py": file_hash(
                    Path(__file__).parents[1] / "src/portfolio_rl/multiasset.py"
                ),
            },
            "input_sha256": {name: file_hash(path) for name, path in price_paths.items()},
        }
    )
    (output / "specification.json").write_text(json.dumps(specification, indent=2) + "\n")
    print(f"Verified {len(rows)} passive references over {len(history)} transitions each")


def main():
    parser = argparse.ArgumentParser(
        description="Check the multi-asset environment against references"
    )
    parser.add_argument("--reference", default="results/passive_baseline")
    parser.add_argument("--output", default="results/environment_validation")
    args = parser.parse_args()
    check_environment(
        {
            "SPY": "data/spy_extended.csv",
            "QQQ": "data/qqq_extended.csv",
            "TLT": "data/tlt_adjusted.csv",
        },
        args.reference,
        args.output,
    )


if __name__ == "__main__":
    main()

import json
from pathlib import Path

import pandas as pd
import pytest
from test_data_backtest import prices_fixture

from portfolio_rl.research import finalize, validate


def test_validation_freezes_winner_before_single_final_evaluation(tmp_path):
    protocol = json.loads(Path("experiments/protocol_v2.json").read_text())
    protocol["candidate_families"] = ["buy_hold", "cash"]
    protocol["validation_windows"] = [["2013-01-01", "2014-12-31"]]
    protocol["holdout"] = ["2015-01-01", "2016-06-30"]
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    prices_path = tmp_path / "prices.csv"
    prices_fixture().to_csv(prices_path, index_label="Date")
    output = tmp_path / "results"
    validate(protocol_path, prices_path, output, ["buy_hold"])
    with pytest.raises(ValueError, match="Complete every registered family"):
        finalize(protocol_path, prices_path, output)
    assert not (output / "selection.json").exists()
    validate(protocol_path, prices_path, output, ["cash"])
    summary = pd.read_csv(output / "validation_summary.csv")
    expected = summary.sort_values("log_return", ascending=False).family.iloc[0]
    result = finalize(protocol_path, prices_path, output)
    frozen = json.loads((output / "selection.json").read_text())
    assert frozen["winner"] == expected
    assert frozen["holdout_used_for_selection"] is False
    assert len(result) == 2
    window = json.loads((output / "holdout_window.json").read_text())
    assert window["training_last_exit"] < window["evaluation_first_decision"]
    with pytest.raises(ValueError, match="already been evaluated"):
        finalize(protocol_path, prices_path, output)

from datetime import date

import pandas as pd
import pytest

from fraud_orders.stream.live import live_summary
from fraud_orders.stream.producer import replay_schedule


def test_replay_schedule(built):
    sch = replay_schedule(built, date(2018, 5, 1), date(2018, 5, 2), seconds_per_day=10)
    secs = [s for s, _ in sch]
    assert sch and secs == sorted(secs) and 0 <= secs[0] and secs[-1] < 20
    assert {o["ts"].date() for _, o in sch} <= {date(2018, 5, 1), date(2018, 5, 2)}
    keys = [(o["ts"], o["order_id"]) for _, o in sch]
    assert keys == sorted(keys)


def test_run_scorer_unreachable_exits_1(tmp_path, capsys):
    from fraud_orders.stream.run_scorer import main
    with pytest.raises(SystemExit) as e:
        main(["--bootstrap", "127.0.0.1:1", "--models", str(tmp_path), "--orders", str(tmp_path / "x.parquet"),
              "--connect-timeout", "2"])
    assert e.value.code == 1 and "127.0.0.1:1" in capsys.readouterr().err


def test_live_summary():
    rows = []
    for i in range(12):
        rows.append({"order_id": f"o{i:02d}", "ts": "2018-05-01T10:00:00", "rule": float(i), "iforest": 0.0,
                     "lgbm": float(12 - i), "_label": {"is_fraud": int(i >= 10), "scenario": "card_testing" if i >= 10 else "normal"}})
    caught, by_scenario = live_summary(pd.DataFrame(rows), k=10)
    assert caught.loc["2018-05-01", "rule"] == 2 and caught.loc["2018-05-01", "lgbm"] == 0
    assert by_scenario.loc["card_testing", "rule"] == 2 and by_scenario.loc["card_testing", "total"] == 2

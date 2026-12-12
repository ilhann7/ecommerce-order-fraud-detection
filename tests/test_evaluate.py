import math

import numpy as np
import pandas as pd
import pytest

from fraud_orders.evaluate import (daily_precision_at_k, device_precision_at_k, evaluate, hard_negative_alarm_rate,
                                   main, pr_auc, scenario_recall_at_k, write_report)


def table(rows):
    return pd.DataFrame(rows, columns=["order_id", "ts", "device_id", "is_fraud", "scenario", "s"]).assign(
        ts=lambda d: pd.to_datetime(d.ts))


def two_days():
    rows = []
    for i in range(12):
        fraud = i in (0, 1, 11)
        rows.append([f"a{i:02d}", "2018-05-01 10:00", f"d{i}", int(fraud), "price_anomaly" if fraud else "normal", 100 - i])
    for i in range(10):
        rows.append([f"b{i:02d}", "2018-05-02 10:00", f"e{i}", 1, "card_testing", 1.0])
    return table(rows)


def test_precision_and_ceiling():
    p, ceil = daily_precision_at_k(two_days(), "s", k=10)
    assert p == pytest.approx((0.2 + 1.0) / 2) and ceil == pytest.approx((0.3 + 1.0) / 2)


def test_zero_fraud_day():
    one_day_no_fraud = table([[f"x{i}", "2018-05-01", f"d{i}", 0, "normal", float(i)] for i in range(15)])
    p, ceil = daily_precision_at_k(one_day_no_fraud, "s", k=10)
    assert p == 0 and ceil == 0


def test_device_level_dedup():
    rows = [[f"f{i}", "2018-05-01", "dev_bad", 1, "card_testing", 10.0 + i] for i in range(5)]
    rows += [[f"n{i}", "2018-05-01", f"dev{i}", 0, "normal", 5.0 - i] for i in range(5)]
    df = table(rows)
    assert device_precision_at_k(df, "s", k=3) == pytest.approx(1 / 3)
    assert daily_precision_at_k(df, "s", k=3)[0] == 1.0


def test_scenario_recall_and_hn_rate():
    df = table([
        ["c1", "2018-05-01", "d1", 1, "card_testing", 9.0],
        ["c2", "2018-05-01", "d2", 1, "card_testing", 1.0],
        ["h1", "2018-05-01", "d3", 0, "hn_traveler", 8.0],
        ["n1", "2018-05-01", "d4", 0, "normal", 2.0],
    ])
    r = scenario_recall_at_k(df, "s", k=2); h = hard_negative_alarm_rate(df, "s", k=2)
    assert r["card_testing"] == 0.5 and h["hn_traveler"] == 1.0
    assert set(r) == {"card_testing"} and set(h) == {"hn_traveler"}


def test_camouflage_recall_split():
    from fraud_orders.evaluate import _metrics
    df = table([
        ["a", "2018-05-01", "d1", 1, "price_anomaly", 9.0],
        ["b", "2018-05-01", "d2", 1, "price_anomaly", 1.0],
        ["c", "2018-05-01", "d3", 1, "bulk_resale", 8.0],
        ["n", "2018-05-01", "d4", 0, "normal", 5.0],
    ]).assign(camouflaged=[False, True, True, False])
    m = _metrics(df, "s", 2)
    assert m["recall_plain"] == 1.0 and m["recall_camouflaged"] == 0.5
    assert "recall_camouflaged" not in _metrics(df.drop(columns="camouflaged"), "s", 2)


def test_ties_broken_by_order_id():
    df = table([[f"o{i}", "2018-05-01", f"d{i}", int(i == 3), "x" if i == 3 else "normal", 1.0] for i in range(6)])
    shuffled = df.sample(frac=1, random_state=0)
    assert daily_precision_at_k(df, "s", k=3) == daily_precision_at_k(shuffled, "s", k=3)
    assert daily_precision_at_k(df, "s", k=3)[0] == pytest.approx(0)
    assert daily_precision_at_k(df, "s", k=4)[0] == pytest.approx(0.25)


def test_pr_auc():
    df = table([["a", "2018-05-01", "d", 1, "x", 0.9], ["b", "2018-05-01", "d", 0, "normal", 0.1]])
    assert pr_auc(df, "s") == 1.0
    assert math.isnan(pr_auc(df.assign(is_fraud=0), "s"))


def test_evaluate_and_report(feature_frame, trained_models, tmp_path):
    res = evaluate(feature_frame, trained_models)
    assert set(res) == {"test1", "test2"}
    for phase, t in res.items():
        assert list(t.index) == ["rule", "iforest", "lgbm", "ensemble"]
        assert {"precision_at_k", "ceiling", "device_precision_at_k", "pr_auc"} <= set(t.columns)
        assert (t.precision_at_k <= t.ceiling + 1e-12).all()
    assert "recall_card_testing" in res["test2"].columns and "recall_card_testing" not in res["test1"].columns
    out = tmp_path / "results.md"
    write_report(res, out)
    text = out.read_text(encoding="utf-8")
    assert "Faz 1" in text and "Faz 2" in text and "| lgbm |" in text


def test_cli(feature_frame, trained_models, tmp_path):
    from fraud_orders.models import save_models
    feature_frame.to_parquet(tmp_path / "f.parquet", index=False)
    save_models(trained_models, tmp_path / "m")
    main(["--features", str(tmp_path / "f.parquet"), "--models", str(tmp_path / "m"), "--out", str(tmp_path / "r.md")])
    assert (tmp_path / "r.md").read_text(encoding="utf-8").startswith("#")

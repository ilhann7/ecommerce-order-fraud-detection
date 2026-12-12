import math

import pandas as pd
import pytest

from fraud_orders.features import FEATURES, FeatureState, build_features, main


def item(product_id="p", qty=1, unit_price=50.0, category="cat", ref_price=50.0):
    return {"product_id": product_id, "category": category, "unit_price": unit_price, "qty": qty, "ref_price": ref_price}


def mk(order_id, ts, account="a", device="d", items=None, amount=None, card=None, **kw):
    if items is None:
        items = [item(unit_price=float(amount) if amount is not None else 50.0)]
    o = {
        "order_id": order_id, "ts": pd.Timestamp(ts), "account_id": account, "home_zip": "01001",
        "payment_type": "credit_card" if card else "boleto", "is_voucher": False, "items": items,
        "account_created_at": pd.Timestamp("2017-01-01"), "device_id": device, "card_hash": card,
        "home_lat": -23.55, "home_lng": -46.63, "ship_zip": "01001", "ship_lat": -23.55, "ship_lng": -46.63,
    }
    o.update(kw)
    return o


def test_feature_names():
    assert len(FEATURES) == 24 and FEATURES[0] == "amount" and FEATURES[-1] == "max_sku_qty_24h"


def test_no_lookahead():
    a = mk("1", "2018-05-01 10:00"); b = mk("2", "2018-05-01 10:05", account="b")
    only_a = build_features(pd.DataFrame([a])).iloc[0]
    with_b = build_features(pd.DataFrame([a, b])).set_index("order_id").loc["1"]
    assert only_a[FEATURES].equals(with_b[FEATURES])


def test_input_order_independent():
    rows = [mk(str(i), "2018-05-01 10:00", card=f"c{i}") for i in range(5)]
    f1 = build_features(pd.DataFrame(rows)).set_index("order_id")
    f2 = build_features(pd.DataFrame(rows[::-1])).set_index("order_id")
    pd.testing.assert_frame_equal(f1.sort_index(), f2.sort_index())


def test_device_distinct_accounts_7d():
    rows = [mk("1", "2018-05-01", account="x"), mk("2", "2018-05-05", account="y"),
            mk("3", "2018-05-09", account="z")]
    f = build_features(pd.DataFrame(rows)).set_index("order_id")
    assert f.loc["3", "device_distinct_accounts_7d"] == 2


def test_zscore():
    rows = [mk("1", "2018-05-01", amount=100), mk("2", "2018-05-02", amount=200),
            mk("3", "2018-05-03", amount=300)]
    f = build_features(pd.DataFrame(rows)).set_index("order_id")
    assert f.loc["3", "cust_amount_zscore"] == pytest.approx(3.0)
    assert f.loc["2", "cust_amount_zscore"] == 0
    assert list(f.cust_prev_orders) == [0, 1, 2]


def test_zscore_zero_std():
    rows = [mk(str(i), f"2018-05-0{i + 1}", amount=100) for i in range(4)]
    f = build_features(pd.DataFrame(rows)).set_index("order_id")
    assert f.loc["3", "cust_amount_zscore"] == 0


def test_new_flags_zero_on_first_order():
    f = build_features(pd.DataFrame([mk("1", "2018-05-01")])).iloc[0]
    assert f.cust_new_category == f.cust_new_device == f.cust_new_card == 0


def test_new_flags_on_change():
    rows = [mk("1", "2018-05-01", card="c1"),
            mk("2", "2018-05-02", device="d2", card="c2", items=[item(category="other")])]
    f = build_features(pd.DataFrame(rows)).set_index("order_id").loc["2"]
    assert f.cust_new_category == f.cust_new_device == f.cust_new_card == 1


def test_card_burst():
    rows = [mk(str(i), f"2018-05-01 10:0{i}", card=f"c{i}") for i in range(4)]
    f = build_features(pd.DataFrame(rows)).set_index("order_id")
    assert f.loc["3", "cust_distinct_cards_1h"] == 4 and f.loc["3", "device_orders_10m"] == 4
    assert f.loc["3", "cust_orders_1h"] == 4 and f.loc["0", "cust_orders_1h"] == 1


def test_windows_exclude_boundary():
    rows = [mk("1", "2018-05-01 10:00"), mk("2", "2018-05-01 11:00"), mk("3", "2018-05-02 10:00")]
    f = build_features(pd.DataFrame(rows)).set_index("order_id")
    assert f.loc["2", "cust_orders_1h"] == 1
    assert f.loc["3", "cust_orders_24h"] == 2


def test_missing_ref_price_ratio_is_one():
    o = mk("1", "2018-05-01", items=[{"product_id": "p", "category": "c",
                                      "unit_price": 10.0, "ref_price": None, "qty": 1}])
    assert build_features(pd.DataFrame([o])).iloc[0].min_price_ratio == 1.0


def test_order_level_features():
    o = mk("1", "2018-05-01 03:30", card="c1", is_voucher=True, ship_zip="20010", ship_lat=-22.91, ship_lng=-43.17,
           items=[item("p", qty=2, unit_price=10.0, ref_price=100.0), item("q", qty=3, unit_price=20.0, ref_price=20.0)])
    f = build_features(pd.DataFrame([o])).iloc[0]
    assert f.amount == 80.0 and f.n_items == 2 and f.max_qty == 3
    assert f.min_price_ratio == pytest.approx(0.1) and f.mean_price_ratio == pytest.approx(0.55)
    assert f.hour == 3 and f.is_voucher == 1 and f.is_credit_card == 1
    assert f.distance_from_home_km == pytest.approx(357, abs=5) and f.ship_is_home == 0
    assert f.account_age_days == pytest.approx(485 + 3.5 / 24)
    assert f.device_voucher_orders_24h == 1


def test_max_sku_qty_24h_across_accounts():
    rows = [mk("1", "2018-05-01 09:00", account="x", items=[item("p", qty=10)]),
            mk("2", "2018-05-01 20:00", account="y", items=[item("p", qty=5)])]
    assert build_features(pd.DataFrame(rows)).set_index("order_id").loc["2", "max_sku_qty_24h"] == 15


def test_device_distinct_ship_zips():
    rows = [mk("1", "2018-05-01", account="x", ship_zip="1"), mk("2", "2018-05-02", account="y", ship_zip="1"),
            mk("3", "2018-05-03", account="z", ship_zip="2")]
    f = build_features(pd.DataFrame(rows)).set_index("order_id")
    assert f.loc["3", "device_distinct_ship_zips_7d"] == 2


def test_process_equals_compute_then_update():
    rows = [mk(str(i), f"2018-05-01 10:0{i}", card=f"c{i}") for i in range(3)]
    a, b = FeatureState(), FeatureState()
    for r in rows:
        f = a.compute(r)
        a.update(r)
        assert f == b.process(r)


def test_all_finite(built):
    f = build_features(built)
    assert list(f.columns[:7]) == ["order_id", "ts", "account_id", "device_id", "period", "is_fraud", "scenario"]
    assert all(math.isfinite(v) for v in f[FEATURES].to_numpy().ravel())
    assert (f.order_id.to_numpy() == built.order_id.to_numpy()).all()


def test_cli(built, tmp_path):
    src, out = tmp_path / "orders.parquet", tmp_path / "features.parquet"
    built.to_parquet(src, index=False)
    main(["--orders", str(src), "--out", str(out)])
    pd.testing.assert_frame_equal(pd.read_parquet(out), build_features(built), check_dtype=False)

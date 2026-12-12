from datetime import date

import numpy as np
import pandas as pd

from fraud_orders.synth_attrs import RefPrices, build_accounts, with_ref_prices


def test_created_before_first_order(small_orders, zip_geo):
    acc = build_accounts(small_orders, zip_geo, np.random.default_rng(0))
    first = small_orders.groupby("account_id").ts.min()
    gap = (first - acc.set_index("account_id").account_created_at).dt.days
    assert len(acc) == small_orders.account_id.nunique()
    assert gap.between(0, 720).all()


def test_device_share(small_orders, zip_geo):
    acc = build_accounts(small_orders, zip_geo, np.random.default_rng(0))
    assert 0.85 <= (acc.devices.str.len() == 1).mean() <= 0.95
    assert acc.devices.str.len().between(1, 2).all()


def test_cards_only_for_card_payers(small_orders, zip_geo):
    acc = build_accounts(small_orders, zip_geo, np.random.default_rng(0)).set_index("account_id")
    payers = set(small_orders.loc[small_orders.payment_type == "credit_card", "account_id"])
    n = acc.cards.str.len()
    assert n[list(payers)].between(1, 2).all()
    assert (n.drop(list(payers)) == 0).all()


def test_deterministic(small_orders, zip_geo):
    a = build_accounts(small_orders, zip_geo, np.random.default_rng(7))
    b = build_accounts(small_orders, zip_geo, np.random.default_rng(7))
    pd.testing.assert_frame_equal(a, b)


def test_card_only_for_credit_card(attached_orders):
    cc = attached_orders.payment_type == "credit_card"
    assert attached_orders.loc[cc, "card_hash"].notna().all()
    assert attached_orders.loc[~cc, "card_hash"].isna().all()


def test_attached_fields_from_account(attached_orders, small_orders, zip_geo):
    acc = build_accounts(small_orders, zip_geo, np.random.default_rng(0)).set_index("account_id")
    for r in attached_orders.head(200).itertuples():
        a = acc.loc[r.account_id]
        assert r.device_id in a.devices
        assert r.card_hash is None or r.card_hash in a.cards
        assert r.ship_zip == r.home_zip and r.ship_lat == r.home_lat and r.ship_lng == r.home_lng
        assert r.account_created_at <= r.ts


def _orders(rows):
    return pd.DataFrame([
        {"order_id": f"o{i}", "ts": pd.Timestamp(ts), "items": [
            {"product_id": pid, "category": cat, "unit_price": price, "qty": 1}]}
        for i, (ts, pid, cat, price) in enumerate(rows)
    ])


def test_ref_price_uses_train_only():
    orders = _orders([
        ("2017-03-01", "p1", "c", 10.0), ("2017-04-01", "p1", "c", 20.0),
        ("2017-05-01", "p1", "c", 30.0), ("2018-06-01", "p1", "c", 1000.0),
    ])
    ref = RefPrices.fit(orders, date(2018, 2, 21))
    assert ref.lookup("p1", "c", fallback=5.0) == 20.0


def test_ref_price_fallbacks():
    orders = _orders([
        ("2017-03-01", "p1", "c", 10.0), ("2017-04-01", "p2", "c", 30.0),
        ("2017-05-01", "p3", "c", 40.0), ("2018-06-01", "p9", "z", 1000.0),
    ])
    ref = RefPrices.fit(orders, date(2018, 2, 21))
    assert ref.lookup("new", "c", fallback=5.0) == 30.0
    assert ref.lookup("new", "zz", fallback=5.0) == 5.0
    assert ref.lookup("p9", "c", fallback=5.0) == 1000.0


def test_ref_price_first_seen_for_unseen_in_train():
    orders = _orders([
        ("2017-03-01", "p1", "c", 10.0), ("2018-06-01", "p2", "c", 70.0),
        ("2018-05-01", "p2", "c", 60.0), ("2018-07-01", "p2", "c", 90.0),
    ])
    ref = RefPrices.fit(orders, date(2018, 2, 21))
    assert ref.lookup("p2", "c", fallback=5.0) == 60.0
    assert ref.lookup("p1", "c", fallback=5.0) == 10.0


def test_with_ref_prices():
    orders = _orders([("2017-03-01", "p1", "c", 10.0), ("2018-06-01", "p9", "z", 70.0)])
    out = with_ref_prices(orders, RefPrices.fit(orders, date(2018, 2, 21)))
    assert out["items"].iloc[0][0]["ref_price"] == 10.0
    assert out["items"].iloc[1][0]["ref_price"] == 70.0
    assert "ref_price" not in orders["items"].iloc[0][0]

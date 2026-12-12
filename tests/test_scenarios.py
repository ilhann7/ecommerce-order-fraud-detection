import pandas as pd

from fraud_orders.geo import haversine_km
from fraud_orders.scenarios import SCENARIOS
from helpers import (DAYS, account_and_prior_orders, hist_amount_mean, order_amount, own_cards,
                     own_devices, prior_categories)

FRAUD_NAMES = {"price_anomaly", "coupon_abuse", "account_takeover", "bulk_resale", "card_testing"}


def test_registry():
    assert set(SCENARIOS) == FRAUD_NAMES


def test_price_anomaly(ctx):
    out = SCENARIOS["price_anomaly"](ctx, DAYS, 1.5)
    assert out
    for o in out:
        ratios = [i["unit_price"] / i["ref_price"] for i in o["items"]]
        assert min(ratios) >= 0.02 and min(ratios) <= 0.15
        assert o["is_fraud"] == 1 and o["scenario"] == "price_anomaly"
        assert o["ts"].date() in DAYS and o["account_created_at"] <= o["ts"]


def test_coupon_abuse(ctx):
    n_before = len(ctx.accounts)
    df = pd.DataFrame(SCENARIOS["coupon_abuse"](ctx, DAYS, 2))
    assert len(df) > 0
    assert (df.payment_type == "voucher").all() and df.is_voucher.all()
    assert df.account_id.is_unique
    assert ((df.ts - df.account_created_at).dt.days <= 2).all()
    assert (df.ts >= df.account_created_at).all()
    for _, g in df.groupby("device_id"):
        assert g.ship_zip.nunique() == 1 and (g.ts.max() - g.ts.min()).days < 14
    assert len(ctx.accounts) == n_before + len(df)
    assert set(df.account_id) <= set(ctx.accounts.account_id)


def test_account_takeover(ctx):
    out = SCENARIOS["account_takeover"](ctx, DAYS, 2)
    assert out
    for o in out:
        acc, hist = account_and_prior_orders(ctx, o)
        assert (o["ts"] - acc.account_created_at).days > 180 and len(hist) >= 1
        assert o["device_id"] not in acc.devices
        assert haversine_km(o["home_lat"], o["home_lng"], o["ship_lat"], o["ship_lng"]) > 300
        assert 1 <= o["ts"].hour <= 5
        assert not {i["category"] for i in o["items"]} & prior_categories(hist)
        assert order_amount(o) >= 4 * hist_amount_mean(hist)


def test_bulk_resale(ctx):
    df = pd.DataFrame(SCENARIOS["bulk_resale"](ctx, DAYS, 1.5))
    assert len(df) > 0
    for _, g in df.groupby(["account_id", "ship_zip"]):
        items = [i for its in g["items"] for i in its]
        assert len({i["product_id"] for i in items}) == 1
        assert 15 <= sum(i["qty"] for i in items) <= 40
        assert all(0.6 <= i["unit_price"] / i["ref_price"] <= 0.7 for i in items)
        assert len(g) in (1, 3, 4) and (g.ts.max() - g.ts.min()) <= pd.Timedelta("1h")


def test_card_testing(ctx):
    df = pd.DataFrame(SCENARIOS["card_testing"](ctx, DAYS, 2))
    assert len(df) > 0
    for _, g in df.groupby(["account_id", df.ts.dt.floor("D")]):
        assert 3 <= len(g) <= 10 and (g.ts.max() - g.ts.min()) <= pd.Timedelta("10min")
        assert g.card_hash.is_unique and (g.payment_type == "credit_card").all()
        assert g.device_id.isin(own_devices(ctx, g.account_id.iloc[0])).all()
        assert not g.card_hash.isin(own_cards(ctx, g.account_id.iloc[0])).any()
        for its in g["items"]:
            assert len(its) == 1 and its[0]["unit_price"] <= 25 and its[0]["unit_price"] == its[0]["ref_price"]


def test_daily_rate(ctx):
    n = len(SCENARIOS["price_anomaly"](ctx, DAYS, 1.5))
    assert 0.6 * 45 <= n <= 1.4 * 45


def test_order_ids_unique(ctx):
    ids = [o["order_id"] for name in sorted(SCENARIOS) for o in SCENARIOS[name](ctx, DAYS, 2)]
    assert len(ids) == len(set(ids))
    assert not set(ids) & set(ctx.orders.order_id)


def camo(ctx):
    ctx.camouflage_share = lambda day: 1.0
    return ctx


def test_default_not_camouflaged(ctx):
    for name in sorted(SCENARIOS):
        assert not any(o["camouflaged"] for o in SCENARIOS[name](ctx, DAYS, 2))


def test_camouflaged_price_anomaly(ctx):
    out = SCENARIOS["price_anomaly"](camo(ctx), DAYS, 1.5)
    assert out and all(o["camouflaged"] for o in out)
    for o in out:
        r = min(i["unit_price"] / i["ref_price"] for i in o["items"])
        assert 0.15 <= r <= 0.45


def test_camouflaged_account_takeover(ctx):
    out = SCENARIOS["account_takeover"](camo(ctx), DAYS, 2)
    assert out and all(o["camouflaged"] for o in out)
    for o in out:
        acc, hist = account_and_prior_orders(ctx, o)
        assert 9 <= o["ts"].hour <= 18
        assert haversine_km(o["home_lat"], o["home_lng"], o["ship_lat"], o["ship_lng"]) > 100
        assert o["device_id"] not in acc.devices
        assert not {i["category"] for i in o["items"]} & prior_categories(hist)
        assert order_amount(o) >= 1.5 * hist_amount_mean(hist)


def test_camouflaged_bulk_resale(ctx):
    df = pd.DataFrame(SCENARIOS["bulk_resale"](camo(ctx), DAYS, 1.5))
    assert len(df) > 0 and df.camouflaged.all()
    for _, g in df.groupby(["account_id", "ship_zip"]):
        items = [i for its in g["items"] for i in its]
        assert 8 <= sum(i["qty"] for i in items) <= 14
        assert all(0.75 <= i["unit_price"] / i["ref_price"] <= 0.9 for i in items)
        assert 1 <= len(g) <= 3


def test_camouflaged_coupon_abuse(ctx):
    df = pd.DataFrame(SCENARIOS["coupon_abuse"](camo(ctx), DAYS, 2))
    assert len(df) > 0 and df.camouflaged.all() and (df.payment_type == "voucher").all()
    assert ((df.ts - df.account_created_at).dt.days <= 10).all()
    assert df.device_id.nunique() > df.ship_zip.nunique()


def test_card_testing_never_camouflaged(ctx):
    assert not any(o["camouflaged"] for o in SCENARIOS["card_testing"](camo(ctx), DAYS, 2))

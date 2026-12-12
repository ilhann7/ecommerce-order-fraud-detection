import pytest

from fraud_orders.geo import haversine_km
from fraud_orders.scenarios import HARD_NEGATIVES
from helpers import DAYS, max_amount, min_amount, order_amount, own_devices, prior_categories, prior_orders


def test_registry():
    assert set(HARD_NEGATIVES) == {"hn_traveler", "hn_gift", "hn_bulk", "hn_device_change"}


@pytest.mark.parametrize("name", ["hn_traveler", "hn_gift", "hn_bulk", "hn_device_change"])
def test_labels_and_volume(ctx, name):
    out = HARD_NEGATIVES[name](ctx, DAYS, 1)
    assert 0.5 * 30 <= len(out) <= 1.5 * 30
    assert all(o["is_fraud"] == 0 and o["scenario"] == name for o in out)
    assert all(o["account_created_at"] <= o["ts"] for o in out)


def test_hn_traveler(ctx):
    for o in HARD_NEGATIVES["hn_traveler"](ctx, DAYS, 1):
        assert o["is_fraud"] == 0 and o["device_id"] in own_devices(ctx, o["account_id"])
        assert haversine_km(o["home_lat"], o["home_lng"], o["ship_lat"], o["ship_lng"]) > 400


def test_hn_gift(ctx):
    for o in HARD_NEGATIVES["hn_gift"](ctx, DAYS, 1):
        assert o["ship_zip"] != o["home_zip"] and not o["is_voucher"]
        assert o["device_id"] in own_devices(ctx, o["account_id"])


def test_hn_bulk(ctx):
    for o in HARD_NEGATIVES["hn_bulk"](ctx, DAYS, 1):
        assert len(prior_orders(ctx, o)) >= 2
        assert 10 <= o["items"][0]["qty"] <= 15
        assert o["items"][0]["unit_price"] == pytest.approx(0.7 * o["items"][0]["ref_price"])


def test_hn_device_change(ctx):
    for o in HARD_NEGATIVES["hn_device_change"](ctx, DAYS, 1):
        hist = prior_orders(ctx, o)
        assert o["device_id"] not in own_devices(ctx, o["account_id"])
        assert {i["category"] for i in o["items"]} <= prior_categories(hist)
        assert min_amount(hist) <= order_amount(o) <= max_amount(hist)

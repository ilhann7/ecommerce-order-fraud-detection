import pytest

from fraud_orders.olist import load_olist


def test_items_aggregate_qty(olist_raw_dir):
    o = load_olist(olist_raw_dir).orders.set_index("order_id")
    assert o.loc["o_two_same"]["items"] == [
        {"product_id": "p1", "category": "moveis", "unit_price": 50.0, "qty": 2}]


def test_unknown_category(olist_raw_dir):
    o = load_olist(olist_raw_dir).orders.set_index("order_id")
    assert o.loc["o_mixed_pay"]["items"][0]["category"] == "unknown"


def test_payment_type_and_voucher(olist_raw_dir):
    r = load_olist(olist_raw_dir).orders.set_index("order_id").loc["o_mixed_pay"]
    assert r.payment_type == "credit_card" and r.is_voucher


def test_canceled_dropped(olist_raw_dir):
    assert "o_canceled" not in set(load_olist(olist_raw_dir).orders.order_id)


def test_account_is_unique_customer(olist_raw_dir):
    o = load_olist(olist_raw_dir).orders.set_index("order_id")
    assert o.loc["o_two_same"].account_id == o.loc["o_mixed_pay"].account_id == "u1"
    assert o.loc["o_two_same"].home_zip == "01001"


def test_zip_geo_median(olist_raw_dir):
    g = load_olist(olist_raw_dir).zip_geo.set_index("zip")
    assert g.loc["01001"].lat == pytest.approx(-23.55)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="olist_orders_dataset.csv"):
        load_olist(tmp_path)

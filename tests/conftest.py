from pathlib import Path

import pandas as pd
import pytest


def write_olist(raw_dir: Path, orders, items, payments, customers, products, geo):
    raw_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(orders, columns=["order_id", "customer_id", "order_status", "order_purchase_timestamp"]).to_csv(raw_dir / "olist_orders_dataset.csv", index=False)
    pd.DataFrame(items, columns=["order_id", "order_item_id", "product_id", "seller_id", "price", "freight_value"]).to_csv(raw_dir / "olist_order_items_dataset.csv", index=False)
    pd.DataFrame(payments, columns=["order_id", "payment_sequential", "payment_type", "payment_installments", "payment_value"]).to_csv(raw_dir / "olist_order_payments_dataset.csv", index=False)
    pd.DataFrame(customers, columns=["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"]).to_csv(raw_dir / "olist_customers_dataset.csv", index=False)
    pd.DataFrame(products, columns=["product_id", "product_category_name"]).to_csv(raw_dir / "olist_products_dataset.csv", index=False)
    pd.DataFrame(geo, columns=["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng", "geolocation_city", "geolocation_state"]).to_csv(raw_dir / "olist_geolocation_dataset.csv", index=False)
    return raw_dir


@pytest.fixture
def olist_raw_dir(tmp_path):
    return write_olist(
        tmp_path / "raw",
        orders=[
            ["o_two_same", "c1", "delivered", "2017-05-01 10:00:00"],
            ["o_mixed_pay", "c2", "delivered", "2017-06-01 12:00:00"],
            ["o_canceled", "c3", "canceled", "2017-06-02 12:00:00"],
        ],
        items=[
            ["o_two_same", 1, "p1", "s1", 50.0, 5.0],
            ["o_two_same", 2, "p1", "s1", 50.0, 5.0],
            ["o_mixed_pay", 1, "p2", "s1", 100.0, 5.0],
            ["o_canceled", 1, "p1", "s1", 50.0, 5.0],
        ],
        payments=[
            ["o_two_same", 1, "credit_card", 1, 100.0],
            ["o_mixed_pay", 1, "credit_card", 1, 80.0],
            ["o_mixed_pay", 2, "voucher", 1, 20.0],
            ["o_canceled", 1, "boleto", 1, 50.0],
        ],
        customers=[
            ["c1", "u1", 1001, "sao paulo", "SP"],
            ["c2", "u1", 1001, "sao paulo", "SP"],
            ["c3", "u2", 1001, "sao paulo", "SP"],
        ],
        products=[["p1", "moveis"], ["p2", None]],
        geo=[
            [1001, -23.50, -46.60, "sao paulo", "SP"],
            [1001, -23.55, -46.63, "sao paulo", "SP"],
            [1001, -23.60, -46.70, "sao paulo", "SP"],
        ],
    )

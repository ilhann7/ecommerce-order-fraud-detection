from pathlib import Path

import numpy as np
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


ZIPS = [
    (1001, -23.55, -46.63), (20010, -22.91, -43.17), (30110, -19.92, -43.94),
    (40010, -12.97, -38.50), (50010, -8.05, -34.88), (60010, -3.73, -38.52),
    (69005, -3.10, -60.02), (70040, -15.79, -47.88), (80010, -25.43, -49.27),
    (90010, -30.03, -51.23), (13010, -22.90, -47.06), (11010, -23.96, -46.33),
]
CATEGORIES = ["moveis", "esporte", "beleza", "informatica", "brinquedos", "cama_mesa", "relogios", "utilidades"]


def synthetic_olist(raw_dir: Path, n_accounts: int, mean_orders: float, seed: int,
                    start="2017-01-01", end="2018-08-31", n_products=120):
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start).value // 10**9
    t1 = pd.Timestamp(end + " 23:59:59").value // 10**9
    products = [[f"p{j}", CATEGORIES[rng.integers(len(CATEGORIES))] if rng.random() > 0.03 else None]
                for j in range(n_products)]
    base = np.round(np.exp(rng.normal(4.0, 1.0, n_products)) + 5, 2)
    orders, items, payments, customers = [], [], [], []
    k = 0
    for i in range(n_accounts):
        z = ZIPS[rng.integers(len(ZIPS))][0]
        n = 1 + rng.poisson(mean_orders - 1)
        for _ in range(n):
            oid, cid = f"o{k}", f"c{k}"
            k += 1
            ts = pd.Timestamp(int(rng.integers(t0, t1)), unit="s")
            status = "canceled" if rng.random() < 0.03 else "delivered"
            orders.append([oid, cid, status, ts.strftime("%Y-%m-%d %H:%M:%S")])
            customers.append([cid, f"u{i}", z, "city", "SP"])
            total, seq = 0.0, 1
            for _ in range(1 + rng.binomial(2, 0.2)):
                j = int(rng.integers(n_products))
                price = float(np.round(base[j] * rng.uniform(0.9, 1.1), 2))
                for _ in range(1 + rng.binomial(2, 0.1)):
                    items.append([oid, seq, f"p{j}", "s1", price, 10.0])
                    seq += 1
                    total += price
            r = rng.random()
            ptype = "credit_card" if r < 0.7 else "boleto" if r < 0.9 else "voucher" if r < 0.97 else "debit_card"
            payments.append([oid, 1, ptype, 1, round(total, 2)])
    geo = [[z, lat + d, lng + d, "city", "SP"] for z, lat, lng in ZIPS for d in (-0.01, 0.0, 0.01)]
    return write_olist(raw_dir, orders, items, payments, customers, products, geo)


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


@pytest.fixture(scope="session")
def small_olist(tmp_path_factory):
    from fraud_orders.olist import load_olist
    return load_olist(synthetic_olist(tmp_path_factory.mktemp("small") / "raw", 1000, 1.5, seed=1))


@pytest.fixture(scope="session")
def small_orders(small_olist):
    return small_olist.orders


@pytest.fixture(scope="session")
def zip_geo(small_olist):
    return small_olist.zip_geo


@pytest.fixture(scope="session")
def attached_orders(small_orders, zip_geo):
    from fraud_orders.synth_attrs import attach_account_fields, build_accounts
    rng = np.random.default_rng(0)
    return attach_account_fields(small_orders, build_accounts(small_orders, zip_geo, rng), rng)


@pytest.fixture(scope="session")
def ctx_source(tmp_path_factory):
    from fraud_orders.olist import load_olist
    return load_olist(synthetic_olist(tmp_path_factory.mktemp("ctx") / "raw", 400, 6, seed=2))


@pytest.fixture
def ctx(ctx_source):
    from datetime import date
    from fraud_orders.scenarios import prepare_context
    return prepare_context(ctx_source.orders, ctx_source.zip_geo, date(2018, 2, 21), np.random.default_rng(3))


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg():
    from fraud_orders.config import load_config
    return load_config(ROOT / "config/simulation.yaml")


@pytest.fixture(scope="session")
def olist_big_raw_dir(tmp_path_factory):
    return synthetic_olist(tmp_path_factory.mktemp("big") / "raw", 300, 10, seed=4)


@pytest.fixture(scope="session")
def built(olist_big_raw_dir, cfg):
    from fraud_orders.build_dataset import build_dataset
    return build_dataset(olist_big_raw_dir, cfg)


@pytest.fixture(scope="session")
def feature_frame(built):
    from fraud_orders.features import build_features
    return build_features(built)


@pytest.fixture(scope="session")
def trained_models(feature_frame):
    from fraud_orders.train import train_all
    return train_all(feature_frame)

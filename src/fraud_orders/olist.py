from dataclasses import dataclass
from pathlib import Path

import pandas as pd

KEPT_STATUSES = {"delivered", "shipped", "invoiced", "processing", "approved"}

FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "geo": "olist_geolocation_dataset.csv",
}


@dataclass
class OlistData:
    orders: pd.DataFrame
    zip_geo: pd.DataFrame


def _read(raw_dir: Path, key: str, **kwargs) -> pd.DataFrame:
    path = Path(raw_dir) / FILES[key]
    if not path.exists():
        raise FileNotFoundError(f"Olist file not found: {path.name} (expected in {raw_dir})")
    return pd.read_csv(path, **kwargs)


def _zip(series: pd.Series) -> pd.Series:
    return series.astype(int).astype(str).str.zfill(5)


def load_olist(raw_dir: Path) -> OlistData:
    orders = _read(raw_dir, "orders", usecols=["order_id", "customer_id", "order_status", "order_purchase_timestamp"])
    items = _read(raw_dir, "items", usecols=["order_id", "product_id", "price"])
    payments = _read(raw_dir, "payments", usecols=["order_id", "payment_type", "payment_value"])
    customers = _read(raw_dir, "customers", usecols=["customer_id", "customer_unique_id", "customer_zip_code_prefix"])
    products = _read(raw_dir, "products", usecols=["product_id", "product_category_name"])
    geo = _read(raw_dir, "geo", usecols=["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"])

    zip_geo = (
        geo.assign(zip=_zip(geo.geolocation_zip_code_prefix))
        .groupby("zip", as_index=False)
        .agg(lat=("geolocation_lat", "median"), lng=("geolocation_lng", "median"))
    )

    orders = orders[orders.order_status.isin(KEPT_STATUSES)]
    customers = customers.assign(home_zip=_zip(customers.customer_zip_code_prefix))
    orders = orders.merge(customers[["customer_id", "customer_unique_id", "home_zip"]], on="customer_id", how="inner")
    orders = orders[orders.home_zip.isin(set(zip_geo.zip))]

    products = products.assign(category=products.product_category_name.fillna("unknown"))
    items = items.merge(products[["product_id", "category"]], on="product_id", how="left")
    items["category"] = items.category.fillna("unknown")
    grouped = (
        items.groupby(["order_id", "product_id", "category", "price"], as_index=False, sort=True)
        .size()
        .rename(columns={"size": "qty", "price": "unit_price"})
    )
    item_lists = grouped.groupby("order_id").apply(
        lambda g: [
            {"product_id": r.product_id, "category": r.category, "unit_price": float(r.unit_price), "qty": int(r.qty)}
            for r in g.itertuples()
        ],
        include_groups=False,
    ).rename("items")

    pay = payments.sort_values(["order_id", "payment_value"], ascending=[True, False])
    main_type = pay.groupby("order_id").payment_type.first().rename("payment_type")
    voucher = payments.assign(v=payments.payment_type.eq("voucher")).groupby("order_id").v.any().rename("is_voucher")

    out = (
        orders.join(item_lists, on="order_id", how="inner")
        .join(main_type, on="order_id", how="left")
        .join(voucher, on="order_id", how="left")
    )
    out = pd.DataFrame(
        {
            "order_id": out.order_id.astype(str),
            "ts": pd.to_datetime(out.order_purchase_timestamp),
            "account_id": out.customer_unique_id.astype(str),
            "home_zip": out.home_zip,
            "payment_type": out.payment_type.fillna("unknown"),
            "is_voucher": out.is_voucher.fillna(False).astype(bool),
            "items": out["items"],
        }
    ).sort_values(["ts", "order_id"], kind="stable").reset_index(drop=True)
    return OlistData(orders=out, zip_geo=zip_geo)

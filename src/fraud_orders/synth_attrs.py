from datetime import date

import numpy as np
import pandas as pd

SECONDS_PER_DAY = 86400
MAX_ACCOUNT_AGE_DAYS = 720
TWO_DEVICE_SHARE = 0.10
TWO_CARD_SHARE = 0.25


def hex_id(rng: np.random.Generator, prefix: str, nbytes: int = 6) -> str:
    return prefix + rng.bytes(nbytes).hex()


def build_accounts(orders: pd.DataFrame, zip_geo: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    ordered = orders.sort_values(["ts", "order_id"], kind="stable")
    first = ordered.groupby("account_id", sort=True).agg(first_ts=("ts", "min"), home_zip=("home_zip", "first"))
    card_payers = set(orders.loc[orders.payment_type == "credit_card", "account_id"])
    n = len(first)
    age_seconds = rng.integers(0, MAX_ACCOUNT_AGE_DAYS * SECONDS_PER_DAY, n)
    created = (first.first_ts - pd.to_timedelta(age_seconds, unit="s")).dt.floor("s")
    n_devices = np.where(rng.random(n) < TWO_DEVICE_SHARE, 2, 1)
    n_cards = np.where(rng.random(n) < TWO_CARD_SHARE, 2, 1)
    devices, cards = [], []
    for acc, nd, nc in zip(first.index, n_devices, n_cards):
        devices.append([hex_id(rng, "d") for _ in range(nd)])
        cards.append([hex_id(rng, "k") for _ in range(nc)] if acc in card_payers else [])
    geo = zip_geo.set_index("zip")
    return pd.DataFrame({
        "account_id": first.index.astype(str),
        "account_created_at": created.to_numpy(),
        "devices": devices,
        "cards": cards,
        "home_zip": first.home_zip.to_numpy(),
        "home_lat": geo.lat.reindex(first.home_zip).to_numpy(dtype=float),
        "home_lng": geo.lng.reindex(first.home_zip).to_numpy(dtype=float),
    })


def attach_account_fields(orders: pd.DataFrame, accounts: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    acc = accounts.set_index("account_id").loc[orders.account_id]
    u_dev = rng.random(len(orders))
    u_card = rng.random(len(orders))
    device_id, card_hash = [], []
    for devs, cards, ptype, ud, uc in zip(acc.devices, acc.cards, orders.payment_type, u_dev, u_card):
        device_id.append(devs[int(ud * len(devs))])
        card_hash.append(cards[int(uc * len(cards))] if ptype == "credit_card" and cards else None)
    out = orders.copy()
    out["account_created_at"] = acc.account_created_at.to_numpy()
    out["device_id"] = device_id
    out["card_hash"] = pd.Series(card_hash, index=out.index, dtype=object)
    out["home_lat"] = acc.home_lat.to_numpy()
    out["home_lng"] = acc.home_lng.to_numpy()
    out["ship_zip"] = out.home_zip
    out["ship_lat"] = out.home_lat
    out["ship_lng"] = out.home_lng
    return out


def explode_items(orders: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"ts": ts, "product_id": it["product_id"], "category": it["category"], "unit_price": float(it["unit_price"])}
        for ts, its in zip(orders.ts, orders["items"]) for it in its
    ]
    return pd.DataFrame(rows, columns=["ts", "product_id", "category", "unit_price"])


class RefPrices:
    def __init__(self, by_product: dict[str, float], by_category: dict[str, float],
                 first_seen: dict[str, float] | None = None):
        self.by_product = by_product
        self.by_category = by_category
        self.first_seen = first_seen or {}

    @classmethod
    def fit(cls, orders: pd.DataFrame, train_end: date) -> "RefPrices":
        train = orders[orders.ts < pd.Timestamp(train_end) + pd.Timedelta(days=1)]
        items = explode_items(train)
        everything = explode_items(orders).sort_values("ts", kind="stable")
        return cls(
            items.groupby("product_id").unit_price.median().to_dict(),
            items.groupby("category").unit_price.median().to_dict(),
            everything.drop_duplicates("product_id").set_index("product_id").unit_price.to_dict(),
        )

    def lookup(self, product_id: str, category: str, fallback: float) -> float:
        if product_id in self.by_product:
            return float(self.by_product[product_id])
        if product_id in self.first_seen:
            return float(self.first_seen[product_id])
        if category in self.by_category:
            return float(self.by_category[category])
        return float(fallback)


def with_ref_prices(orders: pd.DataFrame, ref: RefPrices) -> pd.DataFrame:
    out = orders.copy()
    out["items"] = [
        [{**it, "ref_price": ref.lookup(it["product_id"], it["category"], it["unit_price"])} for it in its]
        for its in orders["items"]
    ]
    return out

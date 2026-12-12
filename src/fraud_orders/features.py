import argparse
import math
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd

from fraud_orders.geo import haversine_km

FEATURES = [
    "amount", "n_items", "max_qty", "min_price_ratio", "mean_price_ratio", "hour", "is_voucher",
    "is_credit_card", "distance_from_home_km", "ship_is_home", "account_age_days", "cust_prev_orders",
    "cust_amount_zscore", "cust_orders_1h", "cust_orders_24h", "cust_new_category", "cust_new_device",
    "cust_new_card", "cust_distinct_cards_1h", "device_distinct_accounts_7d", "device_distinct_ship_zips_7d",
    "device_voucher_orders_24h", "device_orders_10m", "max_sku_qty_24h",
]
META_COLUMNS = ["order_id", "ts", "account_id", "device_id", "period", "is_fraud", "scenario", "camouflaged"]

NS = 10**9
MIN10 = 600 * NS
HOUR = 3600 * NS
DAY = 24 * HOUR
WEEK = 7 * DAY


def missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v == ""


def card_of(order: dict):
    v = order.get("card_hash")
    return None if missing(v) else v


def price_ratio(item: dict) -> float:
    ref = item.get("ref_price")
    if missing(ref) or float(ref) <= 0:
        return 1.0
    return float(item["unit_price"]) / float(ref)


def order_amount(items: list[dict]) -> float:
    return float(sum(float(i["unit_price"]) * int(i["qty"]) for i in items))


class AccountHistory:
    __slots__ = ("n", "mean", "m2", "categories", "devices", "cards")

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.categories: set = set()
        self.devices: set = set()
        self.cards: set = set()

    def add(self, amount: float, categories, device, card) -> None:
        self.n += 1
        delta = amount - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (amount - self.mean)
        self.categories.update(categories)
        self.devices.add(device)
        if card is not None:
            self.cards.add(card)

    def zscore(self, amount: float) -> float:
        if self.n < 2:
            return 0.0
        std = math.sqrt(self.m2 / self.n)
        if std <= 1e-9 * max(1.0, abs(self.mean)):
            return 0.0
        return (amount - self.mean) / std


def in_window(events: deque, t: int, width: int):
    lo = t - width
    for e in reversed(events):
        if e[0] <= lo:
            break
        yield e


def prune(events: deque, t: int, width: int) -> None:
    lo = t - width
    while events and events[0][0] <= lo:
        events.popleft()


class FeatureState:
    def __init__(self):
        self.history: dict[str, AccountHistory] = defaultdict(AccountHistory)
        self.account_events: dict[str, deque] = defaultdict(deque)
        self.device_events: dict[str, deque] = defaultdict(deque)
        self.product_events: dict[str, deque] = defaultdict(deque)

    def compute(self, order: dict) -> dict[str, float]:
        ts = pd.Timestamp(order["ts"])
        t = ts.value
        items = list(order["items"])
        account, device, card = order["account_id"], order["device_id"], card_of(order)
        is_voucher = bool(order["is_voucher"])
        amount = order_amount(items)
        ratios = [price_ratio(i) for i in items] or [1.0]
        hist = self.history.get(account) or AccountHistory()
        prev = hist.n

        acc_1h = list(in_window(self.account_events.get(account, ()), t, HOUR))
        acc_24h = sum(1 for _ in in_window(self.account_events.get(account, ()), t, DAY))
        cards_1h = {c for _, c in acc_1h if c is not None} | ({card} if card is not None else set())
        dev = self.device_events.get(device, deque())
        dev_7d = list(in_window(dev, t, WEEK))
        dev_24h_voucher = sum(1 for e in in_window(dev, t, DAY) if e[3])
        dev_10m = sum(1 for _ in in_window(dev, t, MIN10))

        own_qty: dict[str, int] = defaultdict(int)
        for i in items:
            own_qty[i["product_id"]] += int(i["qty"])
        sku_24h = [
            q + sum(e[1] for e in in_window(self.product_events.get(p, ()), t, DAY))
            for p, q in own_qty.items()
        ]

        created = order.get("account_created_at")
        age = 0.0 if missing(created) or pd.isna(created) else (t - pd.Timestamp(created).value) / DAY
        return {
            "amount": amount,
            "n_items": float(len(items)),
            "max_qty": float(max((int(i["qty"]) for i in items), default=0)),
            "min_price_ratio": float(min(ratios)),
            "mean_price_ratio": float(sum(ratios) / len(ratios)),
            "hour": float(ts.hour),
            "is_voucher": float(is_voucher),
            "is_credit_card": float(order["payment_type"] == "credit_card"),
            "distance_from_home_km": float(haversine_km(order["home_lat"], order["home_lng"],
                                                        order["ship_lat"], order["ship_lng"])),
            "ship_is_home": float(str(order["ship_zip"]) == str(order["home_zip"])),
            "account_age_days": float(age),
            "cust_prev_orders": float(prev),
            "cust_amount_zscore": float(hist.zscore(amount)),
            "cust_orders_1h": float(len(acc_1h) + 1),
            "cust_orders_24h": float(acc_24h + 1),
            "cust_new_category": float(prev > 0 and any(i["category"] not in hist.categories for i in items)),
            "cust_new_device": float(prev > 0 and device not in hist.devices),
            "cust_new_card": float(prev > 0 and card is not None and card not in hist.cards),
            "cust_distinct_cards_1h": float(len(cards_1h)),
            "device_distinct_accounts_7d": float(len({e[1] for e in dev_7d} | {account})),
            "device_distinct_ship_zips_7d": float(len({e[2] for e in dev_7d} | {str(order["ship_zip"])})),
            "device_voucher_orders_24h": float(dev_24h_voucher + is_voucher),
            "device_orders_10m": float(dev_10m + 1),
            "max_sku_qty_24h": float(max(sku_24h, default=0)),
        }

    def update(self, order: dict) -> None:
        t = pd.Timestamp(order["ts"]).value
        items = list(order["items"])
        account, device, card = order["account_id"], order["device_id"], card_of(order)
        self.history[account].add(order_amount(items), [i["category"] for i in items], device, card)
        acc = self.account_events[account]
        acc.append((t, card))
        prune(acc, t, DAY)
        dev = self.device_events[device]
        dev.append((t, account, str(order["ship_zip"]), bool(order["is_voucher"])))
        prune(dev, t, WEEK)
        for i in items:
            prod = self.product_events[i["product_id"]]
            prod.append((t, int(i["qty"])))
            prune(prod, t, DAY)

    def process(self, order: dict) -> dict[str, float]:
        features = self.compute(order)
        self.update(order)
        return features


def build_features(orders: pd.DataFrame) -> pd.DataFrame:
    ordered = orders.sort_values(["ts", "order_id"], kind="stable").reset_index(drop=True)
    state = FeatureState()
    rows = [state.process(r) for r in ordered.to_dict("records")]
    meta = ordered.reindex(columns=META_COLUMNS)
    return pd.concat([meta, pd.DataFrame(rows, columns=FEATURES, dtype=float)], axis=1)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Sipariş tablosundan zaman sıralı özellik tablosu üretir.")
    ap.add_argument("--orders", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    features = build_features(pd.read_parquet(args.orders))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(args.out, index=False)
    print(f"{len(features)} satır, {len(FEATURES)} özellik -> {args.out}")


if __name__ == "__main__":
    main()

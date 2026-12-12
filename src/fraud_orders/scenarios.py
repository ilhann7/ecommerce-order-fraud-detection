import math
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

import numpy as np
import pandas as pd

from fraud_orders.geo import haversine_km
from fraud_orders.synth_attrs import RefPrices, attach_account_fields, build_accounts, with_ref_prices

ORDER_COLUMNS = [
    "order_id", "ts", "account_id", "home_zip", "payment_type", "is_voucher", "items",
    "account_created_at", "device_id", "card_hash", "home_lat", "home_lng",
    "ship_zip", "ship_lat", "ship_lng",
]
DAY_SECONDS = 86400


def order_amount(order: dict) -> float:
    return float(sum(i["unit_price"] * i["qty"] for i in order["items"]))


@dataclass
class SimContext:
    rng: np.random.Generator
    orders: pd.DataFrame
    accounts: pd.DataFrame
    catalog: pd.DataFrame
    zip_geo: pd.DataFrame
    camouflage_share: Callable[[date], float] = field(default=lambda day: 0.0, repr=False)
    _counter: int = field(default=0, repr=False)

    def __post_init__(self):
        self.orders = self.orders.sort_values(["ts", "order_id"], kind="stable").reset_index(drop=True)
        self.accounts = self.accounts.reset_index(drop=True)
        self.catalog = self.catalog[self.catalog.ref_price > 0].sort_values("product_id").reset_index(drop=True)
        self._records = self.orders.to_dict("records")
        self._by_account = {k: np.asarray(v) for k, v in self.orders.groupby("account_id", sort=True).indices.items()}
        self._rec_created = self.orders.account_created_at.to_numpy()
        self._copy_ok = np.array([
            all(i["ref_price"] > 0 and i["unit_price"] / i["ref_price"] >= 0.5 for i in r["items"])
            for r in self._records
        ])
        self._nth_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._acc_index: pd.DataFrame | None = None
        self._base_n = len(self.accounts)
        self._zip_codes = self.zip_geo.zip.to_numpy()
        self._zip_lat = self.zip_geo.lat.to_numpy(dtype=float)
        self._zip_lng = self.zip_geo.lng.to_numpy(dtype=float)
        self._zip_pos = {z: i for i, z in enumerate(self._zip_codes)}

    def is_camouflaged(self, day: date) -> bool:
        share = self.camouflage_share(day)
        if share <= 0:
            return False
        if share >= 1:
            return True
        return bool(self.rng.random() < share)

    def next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}{self._counter:07d}"

    def account(self, account_id: str) -> dict:
        if self._acc_index is None:
            self._acc_index = self.accounts.set_index("account_id", drop=False)
        return self._acc_index.loc[account_id].to_dict()

    def add_accounts(self, rows: list[dict]) -> None:
        if rows:
            self.accounts = pd.concat([self.accounts, pd.DataFrame(rows)], ignore_index=True)
            self._acc_index = None

    def history(self, account_id: str, ts: pd.Timestamp) -> list[dict]:
        idx = self._by_account.get(account_id, ())
        return [self._records[i] for i in idx if self._records[i]["ts"] < ts]

    def eligible_accounts(self, day: date, min_prior: int, min_age_days: float) -> np.ndarray:
        start = pd.Timestamp(day)
        ids, nth_ts, created = self._nth(min_prior)
        mask = created < (start - pd.Timedelta(days=min_age_days)).to_datetime64()
        if min_prior > 0:
            mask &= nth_ts < start.to_datetime64()
        return ids[mask]

    def _nth(self, k: int):
        if k not in self._nth_cache:
            base = self.accounts.iloc[: self._base_n]
            ids = base.account_id.to_numpy()
            created = base.account_created_at.to_numpy()
            if k > 0:
                rank = self.orders.groupby("account_id").cumcount()
                kth = self.orders.loc[rank == k - 1].set_index("account_id").ts
                nth_ts = kth.reindex(ids).to_numpy(dtype="datetime64[ns]")
            else:
                nth_ts = np.full(len(ids), np.datetime64("NaT", "ns"))
            order = np.argsort(ids, kind="stable")
            self._nth_cache[k] = (ids[order], nth_ts[order], created[order])
        return self._nth_cache[k]

    def zip_latlng(self, zip_code: str) -> tuple[float, float]:
        i = self._zip_pos[zip_code]
        return float(self._zip_lat[i]), float(self._zip_lng[i])

    def random_zip(self) -> str:
        return str(self._zip_codes[self.rng.integers(len(self._zip_codes))])

    def far_zip(self, lat: float, lng: float, min_km: float) -> str | None:
        d = haversine_km(lat, lng, self._zip_lat, self._zip_lng)
        idx = np.flatnonzero(d > min_km)
        if len(idx) == 0:
            return None
        return str(self._zip_codes[idx[self.rng.integers(len(idx))]])

    def other_zip(self, zip_code: str) -> str:
        while True:
            z = self.random_zip()
            if z != zip_code or len(self._zip_codes) == 1:
                return z

    def copy_source(self, day: date) -> dict | None:
        start = pd.Timestamp(day).to_datetime64()
        idx = np.flatnonzero(self._copy_ok & (self._rec_created < start))
        if len(idx) == 0:
            return None
        return self._records[idx[self.rng.integers(len(idx))]]

    def random_basket(self) -> list[dict]:
        return [dict(i) for i in self._records[self.rng.integers(len(self._records))]["items"]]


def prepare_context(orders: pd.DataFrame, zip_geo: pd.DataFrame, train_end: date, rng: np.random.Generator) -> SimContext:
    accounts = build_accounts(orders, zip_geo, rng)
    attached = attach_account_fields(orders, accounts, rng)
    ref = RefPrices.fit(attached, train_end)
    priced = with_ref_prices(attached, ref)
    rows = pd.DataFrame(
        [(i["product_id"], i["category"], i["unit_price"]) for its in priced["items"] for i in its],
        columns=["product_id", "category", "unit_price"],
    )
    own = rows.groupby(["product_id", "category"], as_index=False).unit_price.median()
    own["ref_price"] = [ref.lookup(p, c, u) for p, c, u in zip(own.product_id, own.category, own.unit_price)]
    catalog = own.drop_duplicates("product_id")[["product_id", "category", "ref_price"]]
    return SimContext(rng=rng, orders=priced[ORDER_COLUMNS], accounts=accounts, catalog=catalog, zip_geo=zip_geo)


ScenarioFn = Callable[[SimContext, list[date], float], list[dict]]


def ts_in_day(rng: np.random.Generator, day: date, lo_s: int = 0, hi_s: int = DAY_SECONDS) -> pd.Timestamp:
    return pd.Timestamp(day) + pd.Timedelta(seconds=int(rng.integers(lo_s, hi_s)))


def make_item(product: dict, unit_price: float, qty: int) -> dict:
    return {
        "product_id": product["product_id"], "category": product["category"],
        "unit_price": float(unit_price), "qty": int(qty), "ref_price": float(product["ref_price"]),
    }


def own_payment(ctx: SimContext, acc: dict) -> tuple[str, str | None]:
    cards = list(acc["cards"])
    if cards:
        return "credit_card", cards[ctx.rng.integers(len(cards))]
    return "boleto", None


def own_device(ctx: SimContext, acc: dict) -> str:
    devices = list(acc["devices"])
    return devices[ctx.rng.integers(len(devices))]


def make_order(ctx: SimContext, prefix: str, ts: pd.Timestamp, acc: dict, *, device: str, card: str | None,
               payment_type: str, items: list[dict], scenario: str, is_fraud: int,
               ship_zip: str | None = None, camouflaged: bool = False) -> dict:
    ship_zip = ship_zip or acc["home_zip"]
    ship_lat, ship_lng = ctx.zip_latlng(ship_zip)
    return {
        "order_id": ctx.next_id(prefix), "ts": ts, "account_id": acc["account_id"], "home_zip": acc["home_zip"],
        "payment_type": payment_type, "is_voucher": payment_type == "voucher", "items": items,
        "account_created_at": acc["account_created_at"], "device_id": device, "card_hash": card,
        "home_lat": float(acc["home_lat"]), "home_lng": float(acc["home_lng"]),
        "ship_zip": ship_zip, "ship_lat": ship_lat, "ship_lng": ship_lng,
        "is_fraud": is_fraud, "scenario": scenario, "camouflaged": camouflaged,
    }


def pick_unused(ctx: SimContext, candidates: np.ndarray, used: set) -> str | None:
    if len(candidates) == 0:
        return None
    for _ in range(20):
        a = candidates[ctx.rng.integers(len(candidates))]
        if a not in used:
            used.add(a)
            return a
    free = [a for a in candidates if a not in used]
    if not free:
        return None
    a = free[ctx.rng.integers(len(free))]
    used.add(a)
    return a


def price_anomaly(ctx: SimContext, days: list[date], per_day: float) -> list[dict]:
    out = []
    for day in days:
        for _ in range(ctx.rng.poisson(per_day)):
            src = ctx.copy_source(day)
            if src is None:
                continue
            cam = ctx.is_camouflaged(day)
            items = [dict(i) for i in src["items"]]
            j = int(ctx.rng.integers(len(items)))
            ratio = ctx.rng.uniform(0.15, 0.45) if cam else ctx.rng.uniform(0.02, 0.15)
            items[j]["unit_price"] = float(items[j]["ref_price"] * ratio)
            o = {k: src[k] for k in ORDER_COLUMNS}
            o.update(order_id=ctx.next_id("pa"), ts=ts_in_day(ctx.rng, day), items=items,
                     is_fraud=1, scenario="price_anomaly", camouflaged=cam)
            out.append(o)
    return out


COUPON_CLUSTER_DAYS = 14


def coupon_abuse(ctx: SimContext, days: list[date], per_day: float) -> list[dict]:
    day_set = set(days)
    out, new_accounts = [], []
    starts_per_day = per_day / (COUPON_CLUSTER_DAYS * 2)
    for day in days:
        for _ in range(ctx.rng.poisson(starts_per_day)):
            cam = ctx.is_camouflaged(day)
            devices = [ctx.next_id("dv"), ctx.next_id("dv")] if cam else [ctx.next_id("dv")]
            max_age = (10 if cam else 2) * DAY_SECONDS
            zip_code = ctx.random_zip()
            lat, lng = ctx.zip_latlng(zip_code)
            n_orders = 0
            for d in range(COUPON_CLUSTER_DAYS):
                cur = day + pd.Timedelta(days=d).to_pytimedelta()
                if cur not in day_set:
                    continue
                for _ in range(int(ctx.rng.integers(1, 4))):
                    device = devices[n_orders % len(devices)]
                    n_orders += 1
                    ts = ts_in_day(ctx.rng, cur)
                    created = ts - pd.Timedelta(seconds=int(ctx.rng.integers(0, max_age)))
                    acc = {"account_id": ctx.next_id("ac"), "account_created_at": created, "devices": [device],
                           "cards": [], "home_zip": zip_code, "home_lat": lat, "home_lng": lng}
                    new_accounts.append(acc)
                    out.append(make_order(ctx, "ca", ts, acc, device=device, card=None, payment_type="voucher",
                                          items=ctx.random_basket(), scenario="coupon_abuse", is_fraud=1,
                                          camouflaged=cam))
    ctx.add_accounts(new_accounts)
    return out


def takeover_items(ctx: SimContext, hist: list[dict], multiplier: tuple[float, float] = (4, 6)) -> list[dict] | None:
    seen = {i["category"] for o in hist for i in o["items"]}
    pool = ctx.catalog[~ctx.catalog.category.isin(seen)]
    if pool.empty:
        return None
    target = ctx.rng.uniform(*multiplier) * float(np.mean([order_amount(o) for o in hist]))
    sized = pool[(pool.ref_price >= target / 3) & (pool.ref_price <= target)]
    pool = sized if not sized.empty else pool
    product = pool.iloc[int(ctx.rng.integers(len(pool)))].to_dict()
    qty = max(1, math.ceil(target / product["ref_price"]))
    return [make_item(product, product["ref_price"], qty)]


def account_takeover(ctx: SimContext, days: list[date], per_day: float) -> list[dict]:
    day_set = set(days)
    out, used = [], set()
    for day in days:
        for _ in range(ctx.rng.poisson(per_day / 2)):
            acc_id = pick_unused(ctx, ctx.eligible_accounts(day, min_prior=1, min_age_days=181), used)
            if acc_id is None:
                continue
            acc = ctx.account(acc_id)
            cam = ctx.is_camouflaged(day)
            ship = ctx.far_zip(acc["home_lat"], acc["home_lng"], 100 if cam else 300)
            if ship is None:
                continue
            device = ctx.next_id("dv")
            hours = (9, 19) if cam else (1, 6)
            multiplier = (1.5, 3) if cam else (4, 6)
            window = int(ctx.rng.integers(7, 15))
            for _ in range(int(ctx.rng.integers(1, 4))):
                cur = day + pd.Timedelta(days=int(ctx.rng.integers(window))).to_pytimedelta()
                if cur not in day_set:
                    continue
                ts = ts_in_day(ctx.rng, cur, hours[0] * 3600, hours[1] * 3600)
                items = takeover_items(ctx, ctx.history(acc_id, ts), multiplier)
                if items is None:
                    continue
                ptype, card = own_payment(ctx, acc)
                out.append(make_order(ctx, "at", ts, acc, device=device, card=card, payment_type=ptype,
                                      items=items, ship_zip=ship, scenario="account_takeover", is_fraud=1,
                                      camouflaged=cam))
    return out


def split_qty(rng: np.random.Generator, total: int, parts: int) -> list[int]:
    extra = rng.multinomial(total - parts, [1 / parts] * parts)
    return [int(1 + e) for e in extra]


def bulk_resale(ctx: SimContext, days: list[date], per_day: float) -> list[dict]:
    out, used = [], set()
    for day in days:
        for _ in range(ctx.rng.poisson(per_day / 2.25)):
            acc_id = pick_unused(ctx, ctx.eligible_accounts(day, min_prior=0, min_age_days=0), used)
            if acc_id is None:
                continue
            acc = ctx.account(acc_id)
            cam = ctx.is_camouflaged(day)
            product = ctx.catalog.iloc[int(ctx.rng.integers(len(ctx.catalog)))].to_dict()
            price = product["ref_price"] * (ctx.rng.uniform(0.75, 0.9) if cam else ctx.rng.uniform(0.6, 0.7))
            total = int(ctx.rng.integers(8, 15)) if cam else int(ctx.rng.integers(15, 41))
            parts = (2, 4) if cam else (3, 5)
            qtys = [total] if ctx.rng.random() < 0.5 else split_qty(ctx.rng, total, int(ctx.rng.integers(*parts)))
            start = ts_in_day(ctx.rng, day, 0, 23 * 3600)
            offsets = np.sort(ctx.rng.integers(0, 3601, len(qtys)))
            offsets[0] = 0
            ship = ctx.random_zip()
            device = own_device(ctx, acc)
            ptype, card = own_payment(ctx, acc)
            for q, off in zip(qtys, offsets):
                out.append(make_order(ctx, "br", start + pd.Timedelta(seconds=int(off)), acc, device=device,
                                      card=card, payment_type=ptype, items=[make_item(product, price, q)],
                                      ship_zip=ship, scenario="bulk_resale", is_fraud=1, camouflaged=cam))
    return out


CARD_TEST_MAX_PRICE = 25.0


def card_testing(ctx: SimContext, days: list[date], per_day: float) -> list[dict]:
    cheap = ctx.catalog[ctx.catalog.ref_price <= CARD_TEST_MAX_PRICE]
    if cheap.empty:
        return []
    out, used = [], set()
    for day in days:
        for _ in range(ctx.rng.poisson(per_day / 6.5)):
            acc_id = pick_unused(ctx, ctx.eligible_accounts(day, min_prior=1, min_age_days=90), used)
            if acc_id is None:
                continue
            acc = ctx.account(acc_id)
            device = own_device(ctx, acc)
            n = int(ctx.rng.integers(3, 11))
            start = ts_in_day(ctx.rng, day, 0, DAY_SECONDS - 11 * 60)
            for off in np.sort(ctx.rng.integers(0, 601, n)):
                product = cheap.iloc[int(ctx.rng.integers(len(cheap)))].to_dict()
                out.append(make_order(ctx, "ct", start + pd.Timedelta(seconds=int(off)), acc, device=device,
                                      card=ctx.next_id("kc"), payment_type="credit_card",
                                      items=[make_item(product, product["ref_price"], 1)],
                                      scenario="card_testing", is_fraud=1))
    return out


def pick_any(ctx: SimContext, candidates: np.ndarray) -> str | None:
    if len(candidates) == 0:
        return None
    return candidates[ctx.rng.integers(len(candidates))]


def hn_traveler(ctx: SimContext, days: list[date], per_day: float) -> list[dict]:
    out = []
    for day in days:
        for _ in range(ctx.rng.poisson(per_day)):
            acc_id = pick_any(ctx, ctx.eligible_accounts(day, min_prior=1, min_age_days=30))
            if acc_id is None:
                continue
            acc = ctx.account(acc_id)
            ship = ctx.far_zip(acc["home_lat"], acc["home_lng"], 400)
            if ship is None:
                continue
            night = ctx.rng.random() < 0.4
            ts = ts_in_day(ctx.rng, day, 0, 6 * 3600) if night else ts_in_day(ctx.rng, day, 8 * 3600, 23 * 3600)
            ptype, card = own_payment(ctx, acc)
            out.append(make_order(ctx, "ht", ts, acc, device=own_device(ctx, acc), card=card, payment_type=ptype,
                                  items=ctx.random_basket(), ship_zip=ship, scenario="hn_traveler", is_fraud=0))
    return out


def hn_gift(ctx: SimContext, days: list[date], per_day: float) -> list[dict]:
    out = []
    for day in days:
        for _ in range(ctx.rng.poisson(per_day)):
            acc_id = pick_any(ctx, ctx.eligible_accounts(day, min_prior=0, min_age_days=0))
            if acc_id is None:
                continue
            acc = ctx.account(acc_id)
            ptype, card = own_payment(ctx, acc)
            out.append(make_order(ctx, "hg", ts_in_day(ctx.rng, day), acc, device=own_device(ctx, acc), card=card,
                                  payment_type=ptype, items=ctx.random_basket(),
                                  ship_zip=ctx.other_zip(acc["home_zip"]), scenario="hn_gift", is_fraud=0))
    return out


def hn_bulk(ctx: SimContext, days: list[date], per_day: float) -> list[dict]:
    out = []
    for day in days:
        for _ in range(ctx.rng.poisson(per_day)):
            acc_id = pick_any(ctx, ctx.eligible_accounts(day, min_prior=2, min_age_days=0))
            if acc_id is None:
                continue
            acc = ctx.account(acc_id)
            product = ctx.catalog.iloc[int(ctx.rng.integers(len(ctx.catalog)))].to_dict()
            item = make_item(product, 0.7 * product["ref_price"], int(ctx.rng.integers(10, 16)))
            ptype, card = own_payment(ctx, acc)
            out.append(make_order(ctx, "hb", ts_in_day(ctx.rng, day), acc, device=own_device(ctx, acc), card=card,
                                  payment_type=ptype, items=[item], scenario="hn_bulk", is_fraud=0))
    return out


def hn_device_change(ctx: SimContext, days: list[date], per_day: float) -> list[dict]:
    out = []
    for day in days:
        for _ in range(ctx.rng.poisson(per_day)):
            acc_id = pick_any(ctx, ctx.eligible_accounts(day, min_prior=1, min_age_days=0))
            if acc_id is None:
                continue
            acc = ctx.account(acc_id)
            ts = ts_in_day(ctx.rng, day)
            hist = ctx.history(acc_id, ts)
            items = [dict(i) for i in hist[int(ctx.rng.integers(len(hist)))]["items"]]
            ptype, card = own_payment(ctx, acc)
            out.append(make_order(ctx, "hd", ts, acc, device=ctx.next_id("dv"), card=card, payment_type=ptype,
                                  items=items, scenario="hn_device_change", is_fraud=0))
    return out


HARD_NEGATIVES: dict[str, ScenarioFn] = {
    "hn_traveler": hn_traveler,
    "hn_gift": hn_gift,
    "hn_bulk": hn_bulk,
    "hn_device_change": hn_device_change,
}


SCENARIOS: dict[str, ScenarioFn] = {
    "price_anomaly": price_anomaly,
    "coupon_abuse": coupon_abuse,
    "account_takeover": account_takeover,
    "bulk_resale": bulk_resale,
    "card_testing": card_testing,
}

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_orders.config import SimConfig, load_config
from fraud_orders.olist import load_olist
from fraud_orders.scenarios import HARD_NEGATIVES, ORDER_COLUMNS, SCENARIOS, prepare_context

LABEL_COLUMNS = ["is_fraud", "scenario", "camouflaged"]


def day_range(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def assign_periods(ts: pd.Series, config: SimConfig) -> pd.Series:
    period = pd.Series(None, index=ts.index, dtype=object)
    day = ts.dt.normalize()
    for name, (start, end) in config.periods.items():
        period[(day >= pd.Timestamp(start)) & (day <= pd.Timestamp(end))] = name
    return period


TEST_FRAUD_VARIANTS = ("default", "resampled", "camouflaged")


def scenario_days(config: SimConfig, name: str, days: list[date]) -> list[date]:
    windows = config.scenario_windows.get(name, [])
    return [d for d in days if any(a <= d <= b for a, b in windows)]


def build_dataset(raw_dir: Path, config: SimConfig, test_fraud: str = "default") -> pd.DataFrame:
    if test_fraud not in TEST_FRAUD_VARIANTS:
        raise ValueError(f"test_fraud {TEST_FRAUD_VARIANTS} değerlerinden biri olmalı: {test_fraud}")
    data = load_olist(raw_dir)
    rng = np.random.default_rng(config.seed)
    lo, hi = pd.Timestamp(config.start), pd.Timestamp(config.end) + pd.Timedelta(days=1)
    orders = data.orders[(data.orders.ts >= lo) & (data.orders.ts < hi)].reset_index(drop=True)
    ctx = prepare_context(orders, data.zip_geo, config.periods["train"][1], rng)
    ctx.camouflage_share = config.camouflage_share
    all_days = day_range(config.start, config.end)

    generated: list[dict] = []
    for name, fn in SCENARIOS.items():
        generated += fn(ctx, scenario_days(config, name, all_days), config.daily_rates[name])

    normal_per_day = ctx.orders.groupby(ctx.orders.ts.dt.date).size()
    for day in all_days:
        rate = float(normal_per_day.get(day, 0)) * config.hn_share / len(HARD_NEGATIVES)
        for fn in HARD_NEGATIVES.values():
            generated += fn(ctx, [day], rate)

    if test_fraud != "default":
        test_start = config.periods["test1"][0]
        cut = pd.Timestamp(test_start)
        generated = [o for o in generated if not (o["is_fraud"] == 1 and pd.Timestamp(o["ts"]) >= cut)]
        ctx.rng = np.random.default_rng(config.seed + 1)
        if test_fraud == "camouflaged":
            ctx.camouflage_share = lambda day: 1.0
        test_days = [d for d in all_days if d >= test_start]
        for name, fn in SCENARIOS.items():
            generated += [o for o in fn(ctx, scenario_days(config, name, test_days), config.daily_rates[name])
                          if pd.Timestamp(o["ts"]) >= cut]

    normal = ctx.orders.assign(is_fraud=0, scenario="normal", camouflaged=False)
    extra = pd.DataFrame(generated, columns=ORDER_COLUMNS + LABEL_COLUMNS)
    out = pd.concat([normal, extra], ignore_index=True)
    out["ts"] = pd.to_datetime(out.ts)
    out["account_created_at"] = pd.to_datetime(out.account_created_at)
    out["is_fraud"] = out.is_fraud.astype(int)
    out["is_voucher"] = out.is_voucher.astype(bool)
    out["camouflaged"] = out.camouflaged.fillna(False).astype(bool)
    out["card_hash"] = out.card_hash.astype(object).where(out.card_hash.notna(), None)
    out["period"] = assign_periods(out.ts, config)
    out = out[out.period.notna()]
    return out.sort_values(["ts", "order_id"], kind="stable").reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Olist + senaryolarla etiketli sipariş veri seti üretir.")
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    df = build_dataset(args.raw, load_config(args.config))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    counts = df.groupby(["scenario", "period"]).size().unstack(fill_value=0)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(counts)
        days = df.groupby("period").ts.agg(lambda s: s.dt.normalize().nunique())
        print((df[df.is_fraud == 1].groupby("period").size() / days).rename("fraud_per_day").round(2))
    print(f"{len(df)} sipariş -> {args.out}")


if __name__ == "__main__":
    main()

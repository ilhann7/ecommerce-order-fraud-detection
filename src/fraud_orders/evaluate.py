import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_orders.features import FEATURES
from fraud_orders.models import load_models

K = 10
PHASES = {
    "test1": "Faz 1 — test1 (2018-05-01 – 2018-06-14): S1, S3, S4",
    "test2": "Faz 2 — test2 (2018-06-15 – 2018-08-31): S1, S3, S4, S2 ve görülmemiş S5",
}
FRAUD_SCENARIOS = ["price_anomaly", "coupon_abuse", "account_takeover", "bulk_resale", "card_testing"]


def _ranked(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    d = df.assign(_day=df.ts.dt.normalize())
    d = d.sort_values(["_day", score_col, "order_id"], ascending=[True, False, True], kind="stable")
    return d.assign(_rank=d.groupby("_day").cumcount())


def topk_flags(df: pd.DataFrame, score_col: str, k: int = K) -> pd.Series:
    r = _ranked(df, score_col)
    return (r._rank < k).reindex(df.index)


def daily_precision_at_k(df: pd.DataFrame, score_col: str, k: int = K) -> tuple[float, float]:
    r = _ranked(df, score_col)
    tp = r[r._rank < k].groupby("_day").is_fraud.sum()
    frauds = r.groupby("_day").is_fraud.sum()
    tp = tp.reindex(frauds.index, fill_value=0)
    return float((tp / k).mean()), float(np.minimum(1.0, frauds / k).mean())


def device_precision_at_k(df: pd.DataFrame, score_col: str, k: int = K) -> float:
    d = df.assign(_day=df.ts.dt.normalize())
    dev = d.groupby(["_day", "device_id"], as_index=False).agg(score=(score_col, "max"), fraud=("is_fraud", "max"))
    dev = dev.sort_values(["_day", "score", "device_id"], ascending=[True, False, True], kind="stable")
    dev["_rank"] = dev.groupby("_day").cumcount()
    days = dev._day.unique()
    tp = dev[dev._rank < k].groupby("_day").fraud.sum().reindex(days, fill_value=0)
    return float((tp / k).mean())


def pr_auc(df: pd.DataFrame, score_col: str) -> float:
    if df.is_fraud.sum() == 0:
        return float("nan")
    return float(average_precision_score(df.is_fraud, df[score_col]))


def _rate_by_scenario(df: pd.DataFrame, score_col: str, k: int, mask: pd.Series) -> dict[str, float]:
    flags = topk_flags(df, score_col, k)
    sub = df[mask]
    return {name: float(flags[g.index].mean()) for name, g in sub.groupby("scenario", sort=True)}


def scenario_recall_at_k(df: pd.DataFrame, score_col: str, k: int = K) -> dict[str, float]:
    return _rate_by_scenario(df, score_col, k, df.is_fraud == 1)


def hard_negative_alarm_rate(df: pd.DataFrame, score_col: str, k: int = K) -> dict[str, float]:
    return _rate_by_scenario(df, score_col, k, df.scenario.str.startswith("hn_"))


def _metrics(df: pd.DataFrame, score_col: str, k: int) -> dict[str, float]:
    p, ceiling = daily_precision_at_k(df, score_col, k)
    row = {
        "precision_at_k": p,
        "ceiling": ceiling,
        "device_precision_at_k": device_precision_at_k(df, score_col, k),
        "pr_auc": pr_auc(df, score_col),
    }
    recalls = scenario_recall_at_k(df, score_col, k)
    row.update({f"recall_{s}": recalls[s] for s in FRAUD_SCENARIOS if s in recalls})
    if "camouflaged" in df.columns:
        flags = topk_flags(df, score_col, k)
        fraud = df[(df.is_fraud == 1) & (df.scenario != "card_testing")]
        cam = fraud.camouflaged.astype(bool)
        if cam.any():
            row["recall_camouflaged"] = float(flags[fraud.index[cam]].mean())
            row["recall_plain"] = float(flags[fraud.index[~cam]].mean()) if (~cam).any() else float("nan")
    row.update({f"alarm_{s}": v for s, v in hard_negative_alarm_rate(df, score_col, k).items()})
    return row


def evaluate(features: pd.DataFrame, models: dict, k: int = K) -> dict[str, pd.DataFrame]:
    results = {}
    for phase in PHASES:
        sub = features[features.period == phase]
        rows = {}
        for name, model in models.items():
            scored = sub.assign(_score=model.score(sub[FEATURES]))
            rows[name] = _metrics(scored, "_score", k)
        results[phase] = pd.DataFrame.from_dict(rows, orient="index")
    return results


def _fmt(v) -> str:
    return "—" if pd.isna(v) else f"{v:.3f}"


def _md_table(df: pd.DataFrame) -> str:
    lines = ["| model | " + " | ".join(df.columns) + " |", "|---|" + "---:|" * len(df.columns)]
    lines += [f"| {idx} | " + " | ".join(_fmt(v) for v in row) + " |" for idx, row in df.iterrows()]
    return "\n".join(lines)


def write_report(results: dict[str, pd.DataFrame], path: Path, k: int = K) -> None:
    parts = [f"# Sonuçlar\n\nGünlük k = {k}. `precision_at_k` günlük top-k'deki fraud oranının gün ortalaması; "
             "`ceiling` aynı metriğin ulaşılabilir tavanı (`min(1, F_d/k)` ortalaması). "
             "`recall_*` senaryonun siparişlerinden günlük top-k'ye girenlerin oranı; "
             "`alarm_*` meşru aykırı siparişlerden top-k'ye girenlerin oranı (düşük iyi)."]
    for phase, title in PHASES.items():
        if phase not in results:
            continue
        t = results[phase]
        main_cols = [c for c in ["precision_at_k", "ceiling", "device_precision_at_k", "pr_auc"] if c in t]
        parts.append(f"## {title}\n\n### Genel\n\n{_md_table(t[main_cols])}")
        rec = [c for c in t.columns if c.startswith("recall_")]
        if rec:
            parts.append(f"### Senaryo bazında recall@k\n\n{_md_table(t[rec].rename(columns=lambda c: c[7:]))}")
        alarm = [c for c in t.columns if c.startswith("alarm_")]
        if alarm:
            parts.append(f"### Meşru aykırı yanlış alarm oranı\n\n{_md_table(t[alarm].rename(columns=lambda c: c[6:]))}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Modelleri test Faz 1 / Faz 2 üzerinde değerlendirir.")
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=K)
    args = ap.parse_args(argv)
    results = evaluate(pd.read_parquet(args.features), load_models(args.models), args.k)
    write_report(results, args.out, args.k)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        for phase, t in results.items():
            print(f"== {phase} ==\n{t}")
    print(f"Rapor -> {args.out}")


if __name__ == "__main__":
    main()

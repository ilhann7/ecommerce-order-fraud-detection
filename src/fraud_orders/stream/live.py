import pandas as pd

from fraud_orders.models import MODEL_NAMES


def flatten_scores(df: pd.DataFrame) -> pd.DataFrame:
    labels = df["_label"].apply(lambda v: v if isinstance(v, dict) else {})
    return df.assign(
        ts=pd.to_datetime(df.ts),
        is_fraud=labels.apply(lambda v: int(v.get("is_fraud") or 0)),
        scenario=labels.apply(lambda v: v.get("scenario") or "?"),
    )


def live_summary(scores: pd.DataFrame, k: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = flatten_scores(scores)
    d["day"] = d.ts.dt.strftime("%Y-%m-%d")
    models = [m for m in MODEL_NAMES if m in d.columns]
    caught, scen = {}, {"total": d.groupby("scenario").size()}
    for m in models:
        ranked = d.sort_values(["day", m, "order_id"], ascending=[True, False, True], kind="stable")
        top = ranked[ranked.groupby("day").cumcount() < k]
        caught[m] = top.groupby("day").is_fraud.sum()
        scen[m] = top.groupby("scenario").size()
    caught_df = pd.DataFrame(caught).fillna(0).astype(int)
    scen_df = pd.DataFrame(scen).fillna(0).astype(int)
    scen_df = scen_df.loc[[s for s in scen_df.index if s != "normal"]]
    return caught_df, scen_df[["total", *models]]

import json

import numpy as np
import pandas as pd

from fraud_orders.features import FEATURES, build_features
from fraud_orders.stream.messages import decode_order, encode_order
from fraud_orders.stream.scorer import Scorer


def test_roundtrip(built):
    o = built.iloc[0].to_dict()
    d = decode_order(encode_order(o))
    assert d["ts"] == o["ts"] and d["items"] == o["items"] and d["_label"]["scenario"] == o["scenario"]
    assert d["account_created_at"] == o["account_created_at"] and "period" not in d
    assert "is_fraud" not in d and d["_label"]["is_fraud"] == o["is_fraud"]
    assert "camouflaged" not in d and d["_label"]["camouflaged"] == o["camouflaged"]


def test_encode_is_plain_json_from_parquet(built, tmp_path):
    built.head(50).to_parquet(tmp_path / "o.parquet", index=False)
    for r in pd.read_parquet(tmp_path / "o.parquet").to_dict("records"):
        msg = json.loads(encode_order(r).decode("utf-8"))
        assert isinstance(msg["items"], list) and isinstance(msg["ts"], str)


def test_scorer_matches_offline(built, trained_models):
    feats = build_features(built)
    split = len(built) // 2
    s = Scorer(trained_models, (r for r in built.iloc[:split].to_dict("records")))
    live = [s.score(decode_order(encode_order(r))) for r in built.iloc[split:].to_dict("records")]
    X = feats.iloc[split:][FEATURES]
    for k in ("rule", "iforest", "lgbm", "ensemble"):
        np.testing.assert_allclose([x[k] for x in live], trained_models[k].score(X), atol=1e-9)
    assert live[0]["order_id"] == built.iloc[split].order_id
    assert pd.Timestamp(live[0]["ts"]) == built.iloc[split].ts
    assert set(live[0]) == {"order_id", "ts", "rule", "iforest", "lgbm", "ensemble", "_label"}


def test_scorer_skips_out_of_order(built, trained_models):
    records = built.iloc[:200].to_dict("records")
    s = Scorer(trained_models, records[:100])
    first = s.score(records[150])
    assert first is not None
    assert s.score(records[120]) is None
    replay = Scorer(trained_models, records[:100])
    assert replay.score(records[150]) == first

import json
import math

import numpy as np
import pandas as pd

TIME_FIELDS = ("ts", "account_created_at")
LABEL_FIELDS = ("is_fraud", "scenario", "camouflaged")
DROPPED_FIELDS = ("period",)


def to_plain(v):
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, dict):
        return {k: to_plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [to_plain(x) for x in v]
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(v) else float(v)
    if v is pd.NaT:
        return None
    return v


def encode_order(order: dict) -> bytes:
    body = {k: v for k, v in order.items() if k not in LABEL_FIELDS + DROPPED_FIELDS}
    label = {k: order[k] for k in LABEL_FIELDS if k in order}
    if label:
        body["_label"] = label
    return json.dumps(to_plain(body), ensure_ascii=False).encode("utf-8")


def decode_order(b: bytes) -> dict:
    d = json.loads(b.decode("utf-8"))
    for k in TIME_FIELDS:
        if d.get(k) is not None:
            d[k] = pd.Timestamp(d[k])
    return d

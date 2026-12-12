from typing import Iterable

import pandas as pd

from fraud_orders.features import FEATURES, FeatureState
from fraud_orders.models import MODEL_NAMES


class Scorer:
    def __init__(self, models: dict, warmup: Iterable[dict]):
        self.models = models
        self.state = FeatureState()
        self.warmed = 0
        for order in warmup:
            self.state.update(order)
            self.warmed += 1

    def score(self, order: dict) -> dict:
        features = self.state.process(order)
        X = pd.DataFrame([features], columns=FEATURES, dtype=float)
        out = {"order_id": order["order_id"], "ts": pd.Timestamp(order["ts"]).isoformat()}
        for name in MODEL_NAMES:
            out[name] = float(self.models[name].score(X)[0])
        out["_label"] = order.get("_label")
        return out

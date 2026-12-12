from typing import Iterable

import pandas as pd

from fraud_orders.features import FEATURES, FeatureState
from fraud_orders.models import MODEL_NAMES


class Scorer:
    def __init__(self, models: dict, warmup: Iterable[dict]):
        self.models = models
        self.state = FeatureState()
        self.warmed = 0
        self.skipped = 0
        self.last_key: tuple | None = None
        for order in warmup:
            self.state.update(order)
            self.last_key = self._key(order)
            self.warmed += 1

    @staticmethod
    def _key(order: dict) -> tuple:
        return pd.Timestamp(order["ts"]), str(order["order_id"])

    def score(self, order: dict) -> dict | None:
        key = self._key(order)
        if self.last_key is not None and key <= self.last_key:
            self.skipped += 1
            return None
        self.last_key = key
        features = self.state.process(order)
        X = pd.DataFrame([features], columns=FEATURES, dtype=float)
        out = {"order_id": order["order_id"], "ts": pd.Timestamp(order["ts"]).isoformat()}
        for name in MODEL_NAMES:
            out[name] = float(self.models[name].score(X)[0])
        out["_label"] = order.get("_label")
        return out

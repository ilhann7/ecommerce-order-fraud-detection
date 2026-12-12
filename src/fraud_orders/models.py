from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

MODEL_NAMES = ("rule", "iforest", "lgbm", "ensemble")


class RuleModel:
    def score(self, X: pd.DataFrame) -> np.ndarray:
        rules = (
            (X["min_price_ratio"] < 0.3).astype(int)
            + (X["max_qty"] >= 10).astype(int)
            + ((X["distance_from_home_km"] > 300) & X["hour"].between(0, 5)).astype(int)
            + (X["device_distinct_accounts_7d"] >= 3).astype(int)
        )
        return rules.to_numpy(dtype=float) + np.minimum(X["amount"].to_numpy(dtype=float), 999_999) / 1_000_000


class IForestModel:
    def __init__(self, random_state: int = 0, n_estimators: int = 200):
        self.random_state = random_state
        self.model = IsolationForest(n_estimators=n_estimators, random_state=random_state, n_jobs=1)
        self.columns: list[str] = []

    def fit(self, X: pd.DataFrame) -> "IForestModel":
        self.columns = list(X.columns)
        self.model.fit(X[self.columns].to_numpy(dtype=float))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return -self.model.decision_function(X[self.columns].to_numpy(dtype=float))


class LGBMModel:
    def __init__(self, random_state: int = 0):
        self.random_state = random_state
        self.model: lgb.LGBMClassifier | None = None
        self.columns: list[str] = []

    def fit(self, X: pd.DataFrame, y, X_val: pd.DataFrame | None = None, y_val=None) -> "LGBMModel":
        self.columns = list(X.columns)
        y = np.asarray(y, dtype=int)
        pos = int(y.sum())
        neg = len(y) - pos
        has_val = X_val is not None and y_val is not None and 0 < int(np.sum(y_val)) < len(y_val)
        self.model = lgb.LGBMClassifier(
            n_estimators=1000 if has_val else 300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            scale_pos_weight=neg / max(pos, 1),
            random_state=self.random_state,
            deterministic=True,
            force_row_wise=True,
            n_jobs=1,
            verbose=-1,
        )
        kwargs = {}
        if has_val:
            kwargs = {
                "eval_X": X_val[self.columns],
                "eval_y": np.asarray(y_val, dtype=int),
                "eval_metric": "average_precision",
                "callbacks": [lgb.early_stopping(50, first_metric_only=True, verbose=False)],
            }
            self.model.set_params(metric="average_precision")
        self.model.fit(X[self.columns], y, **kwargs)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.columns])[:, 1]


class EnsembleModel:
    def __init__(self, components: dict[str, object]):
        self.components = components
        self.reference: dict[str, np.ndarray] = {}

    def fit(self, X: pd.DataFrame) -> "EnsembleModel":
        self.reference = {name: np.sort(m.score(X)) for name, m in self.components.items()}
        return self

    def percentiles(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        return {
            name: np.searchsorted(self.reference[name], m.score(X), side="right") / len(self.reference[name])
            for name, m in self.components.items()
        }

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return np.max(np.vstack(list(self.percentiles(X).values())), axis=0)


def save_models(models: dict[str, object], dir: Path) -> None:
    dir = Path(dir)
    dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, dir / f"{name}.joblib")


def load_models(dir: Path) -> dict[str, object]:
    dir = Path(dir)
    out = {}
    for name in MODEL_NAMES:
        path = dir / f"{name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Model dosyası yok: {path}")
        out[name] = joblib.load(path)
    return out

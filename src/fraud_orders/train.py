import argparse
from pathlib import Path

import pandas as pd

from fraud_orders.features import FEATURES
from fraud_orders.models import EnsembleModel, IForestModel, LGBMModel, RuleModel, save_models


def train_all(features: pd.DataFrame, random_state: int = 0) -> dict[str, object]:
    train = features[features.period == "train"]
    val = features[features.period == "val"]
    X = train[FEATURES]
    iforest = IForestModel(random_state=random_state).fit(X)
    lgbm = LGBMModel(random_state=random_state).fit(X, train.is_fraud, val[FEATURES], val.is_fraud)
    return {
        "rule": RuleModel(),
        "iforest": iforest,
        "lgbm": lgbm,
        "ensemble": EnsembleModel({"lgbm": lgbm, "iforest": iforest}).fit(X),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Kural, Isolation Forest ve LightGBM modellerini eğitir.")
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--random-state", type=int, default=0)
    args = ap.parse_args(argv)
    models = train_all(pd.read_parquet(args.features), args.random_state)
    save_models(models, args.out)
    print(f"LightGBM ağaç sayısı: {models['lgbm'].model.best_iteration_ or models['lgbm'].model.n_estimators}")
    print(f"Modeller -> {args.out}")


if __name__ == "__main__":
    main()

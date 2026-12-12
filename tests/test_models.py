import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_orders.features import FEATURES
from fraud_orders.models import EnsembleModel, IForestModel, LGBMModel, RuleModel, load_models, save_models
from fraud_orders.train import main, train_all


def frame(n=None, **cols):
    n = n or len(next(iter(cols.values())))
    df = pd.DataFrame(0.0, index=range(n), columns=FEATURES)
    for k, v in cols.items():
        df[k] = v
    return df


def test_rule_counts():
    X = frame(min_price_ratio=[0.1, 0.9], max_qty=[12, 1], amount=[50, 50])
    assert np.floor(RuleModel().score(X)).tolist() == [2, 0]


def test_rule_all_four_and_tiebreak():
    X = frame(min_price_ratio=[0.1, 1.0, 1.0], max_qty=[10, 1, 1], distance_from_home_km=[301, 0, 0],
              hour=[5, 12, 12], device_distinct_accounts_7d=[3, 1, 1], amount=[5e6, 100, 200])
    s = RuleModel().score(X)
    assert np.floor(s).tolist() == [4, 0, 0] and s[2] > s[1] and s[0] < 5


def test_iforest_outlier_scores_higher():
    rng = np.random.default_rng(0)
    X = frame(500, amount=rng.normal(100, 10, 500), hour=rng.integers(8, 20, 500).astype(float))
    X = pd.concat([X, frame(amount=[5000.0], hour=[3.0])], ignore_index=True)
    s = IForestModel(random_state=0).fit(X).score(X)
    assert s.argmax() == len(X) - 1


def test_lgbm_learns_separable():
    rng = np.random.default_rng(1)

    def make(n):
        X = frame(n, min_price_ratio=rng.uniform(0, 1, n), amount=rng.normal(100, 30, n))
        return X, (X.min_price_ratio < 0.2).astype(int).to_numpy()

    (X, y), (Xv, yv), (Xt, yt) = make(2000), make(500), make(500)
    m = LGBMModel(random_state=0).fit(X, y, Xv, yv)
    assert average_precision_score(yt, m.score(Xt)) > 0.95


def test_train_ignores_test_labels(feature_frame):
    a = train_all(feature_frame)
    flipped = feature_frame.assign(is_fraud=np.where(feature_frame.period.str.startswith("test"),
                                                     1 - feature_frame.is_fraud, feature_frame.is_fraud))
    b = train_all(flipped)
    X = feature_frame[FEATURES]
    for k in ("iforest", "lgbm"):
        np.testing.assert_allclose(a[k].score(X), b[k].score(X))


def test_save_load_roundtrip(tmp_path, trained_models, feature_frame):
    save_models(trained_models, tmp_path)
    m2 = load_models(tmp_path)
    assert set(m2) == {"rule", "iforest", "lgbm", "ensemble"}
    for k in trained_models:
        np.testing.assert_allclose(trained_models[k].score(feature_frame[FEATURES]),
                                   m2[k].score(feature_frame[FEATURES]))


def test_cli(tmp_path, feature_frame):
    src = tmp_path / "features.parquet"
    feature_frame.to_parquet(src, index=False)
    main(["--features", str(src), "--out", str(tmp_path / "models")])
    assert set(load_models(tmp_path / "models")) == {"rule", "iforest", "lgbm", "ensemble"}


class Stub:
    def __init__(self, sign):
        self.sign = sign

    def score(self, X):
        return self.sign * X["amount"].to_numpy(dtype=float)


def test_ensemble_max_of_train_percentiles():
    X_train = frame(amount=np.arange(1, 101, dtype=float))
    m = EnsembleModel({"a": Stub(1), "b": Stub(-1)}).fit(X_train)
    s = m.score(frame(amount=[100.0, 1.0, 50.0, 1000.0]))
    np.testing.assert_allclose(s, [1.0, 1.0, 0.51, 1.0])


def test_train_all_ensemble_combines_lgbm_and_iforest(trained_models, feature_frame):
    e = trained_models["ensemble"]
    assert set(e.components) == {"lgbm", "iforest"}
    X = feature_frame[FEATURES]
    s = e.score(X)
    assert ((s >= 0) & (s <= 1)).all()
    train = (feature_frame.period == "train").to_numpy()
    lg = trained_models["lgbm"].score(X)
    ref = np.sort(lg[train])
    assert (s >= np.searchsorted(ref, lg, side="right") / len(ref) - 1e-12).all()

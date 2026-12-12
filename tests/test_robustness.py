import pandas as pd
import pytest

from fraud_orders.build_dataset import build_dataset
from fraud_orders.robustness import main

TEST_START = pd.Timestamp("2018-05-01")


@pytest.fixture(scope="module")
def camouflaged(olist_big_raw_dir, cfg):
    return build_dataset(olist_big_raw_dir, cfg, test_fraud="camouflaged")


def test_pre_test_period_unchanged(built, camouflaged):
    a = built[built.ts < TEST_START].reset_index(drop=True)
    b = camouflaged[camouflaged.ts < TEST_START].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_test_period_normal_orders_unchanged(built, camouflaged):
    a = built[(built.ts >= TEST_START) & (built.scenario == "normal")].reset_index(drop=True)
    b = camouflaged[(camouflaged.ts >= TEST_START) & (camouflaged.scenario == "normal")].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_test_fraud_all_camouflaged(camouflaged):
    f = camouflaged[(camouflaged.ts >= TEST_START) & (camouflaged.is_fraud == 1)]
    other = f[f.scenario != "card_testing"]
    assert len(other) > 0 and other.camouflaged.all()
    assert camouflaged.order_id.is_unique


def test_resampled_keeps_schedule(olist_big_raw_dir, cfg, built):
    r = build_dataset(olist_big_raw_dir, cfg, test_fraud="resampled")
    f = r[(r.ts >= TEST_START) & (r.is_fraud == 1) & (r.scenario != "card_testing")]
    assert 0 < f.camouflaged.mean() < 1
    assert not r[r.ts >= TEST_START].order_id.isin(built[built.ts >= TEST_START].order_id).all()


def test_unknown_variant_rejected(olist_big_raw_dir, cfg):
    with pytest.raises(ValueError):
        build_dataset(olist_big_raw_dir, cfg, test_fraud="nope")


def test_cli_writes_report(olist_big_raw_dir, trained_models, tmp_path):
    from conftest import ROOT
    from fraud_orders.models import save_models
    save_models(trained_models, tmp_path / "m")
    out = tmp_path / "robustness.md"
    main(["--raw", str(olist_big_raw_dir), "--config", str(ROOT / "config/simulation.yaml"),
          "--models", str(tmp_path / "m"), "--out", str(out)])
    text = out.read_text(encoding="utf-8")
    assert "Faz 1" in text and "Faz 2" in text and "| lgbm |" in text and "kamuflajlı" in text

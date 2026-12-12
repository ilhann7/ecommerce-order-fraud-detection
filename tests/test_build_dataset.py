import pandas as pd

from fraud_orders.build_dataset import build_dataset, main


def test_build_deterministic(olist_big_raw_dir, cfg, built):
    pd.testing.assert_frame_equal(build_dataset(olist_big_raw_dir, cfg), built)


def test_calendar_respected(built):
    s5 = built[built.scenario == "card_testing"]
    assert len(s5) > 0 and (s5.ts >= "2018-06-15").all()
    s2 = built[built.scenario == "coupon_abuse"]
    assert len(s2) > 0 and not s2.period.isin(["val", "gap2", "test1"]).any()
    s4 = built[built.scenario == "bulk_resale"]
    assert not ((s4.ts >= "2017-09-01") & (s4.ts < "2018-01-01")).any()


def test_ids_unique_and_sorted(built):
    assert built.order_id.is_unique
    assert built.equals(built.sort_values(["ts", "order_id"], kind="stable"))


def test_periods_and_labels(built):
    assert built.period.notna().all()
    assert (built.ts >= "2017-01-01").all() and (built.ts < "2018-09-01").all()
    assert set(built.scenario) >= {"normal", "price_anomaly", "account_takeover", "bulk_resale"}
    assert (built.is_fraud == (~built.scenario.str.startswith("hn_") & (built.scenario != "normal"))).all()


def test_cli_writes_parquet(olist_big_raw_dir, tmp_path, capsys):
    from conftest import ROOT
    out = tmp_path / "orders.parquet"
    main(["--raw", str(olist_big_raw_dir), "--config", str(ROOT / "config/simulation.yaml"), "--out", str(out)])
    df = pd.read_parquet(out)
    assert len(df) > 0 and "card_testing" in capsys.readouterr().out


def test_camouflage_grows_over_time(built):
    assert built.camouflaged.dtype == bool
    assert not built.loc[built.is_fraud == 0, "camouflaged"].any()
    f = built[(built.is_fraud == 1) & (built.scenario != "card_testing")]
    train = f[f.period == "train"].camouflaged.mean()
    test = f[f.period.isin(["test1", "test2"])].camouflaged.mean()
    assert 0 < train < test

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from fraud_orders.config import load_config
from fraud_orders.geo import haversine_km

ROOT = Path(__file__).resolve().parents[1]


def test_period_of():
    c = load_config(ROOT / "config/simulation.yaml")
    assert c.period_of(pd.Timestamp("2018-02-25 10:00")) == "gap1"
    assert c.period_of(pd.Timestamp("2018-06-15 00:00")) == "test2"
    assert c.period_of(pd.Timestamp("2016-12-31 23:59")) is None


def test_config_values():
    c = load_config(ROOT / "config/simulation.yaml")
    assert c.seed == 42 and c.hn_share == 0.015
    assert c.periods["test1"] == (date(2018, 5, 1), date(2018, 6, 14))
    assert c.scenario_windows["card_testing"] == [(date(2018, 6, 15), date(2018, 8, 31))]
    assert c.daily_rates["coupon_abuse"] == 2


def test_haversine_sp_rio():
    assert haversine_km(-23.55, -46.63, -22.91, -43.17) == pytest.approx(357, abs=5)


def test_camouflage_schedule():
    c = load_config(ROOT / "config/simulation.yaml")
    assert c.camouflage_share(c.start) == pytest.approx(0.05)
    assert c.camouflage_share(c.end) == pytest.approx(0.5)
    mid = c.camouflage_share(date(2017, 10, 31))
    assert 0.05 < mid < 0.5
    assert c.camouflage_share(date(2018, 6, 1)) > c.camouflage_share(date(2017, 6, 1))

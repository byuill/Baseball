"""Offline checks for the standalone baseball card utility."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def card():
    path = Path(__file__).resolve().parents[2] / "super_baseball_card.py"
    spec = importlib.util.spec_from_file_location("super_baseball_card", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_batting_total(card):
    df = pd.DataFrame([{"AB": 100, "PA": 112, "H": 30, "2B": 5, "3B": 1,
                        "HR": 4, "BB": 10, "HBP": 1, "SF": 1}])
    r = card.calculate_batting_career(df)
    assert r["AVG"] == pytest.approx(.3)
    assert r["SLG"] == pytest.approx(.49)
    assert r["OBP"] == pytest.approx(41 / 112)


def test_pitching_partial_innings(card):
    df = pd.DataFrame([{"IP": 10.2, "ER": 2, "BB": 2, "H": 8, "SO": 10},
                       {"IP": 2.1, "ER": 1, "BB": 1, "H": 2, "SO": 3}])
    r = card.calculate_pitching_career(df)
    assert r["IP"] == 13
    assert r["ERA"] == pytest.approx(27 / 13)
    assert r["WHIP"] == pytest.approx(1)
    assert r["K/9"] == pytest.approx(9)


def test_no_obp_denominator(card):
    r = card.calculate_batting_career(pd.DataFrame([{"PA": 1}]))
    assert r["OBP"] == 0

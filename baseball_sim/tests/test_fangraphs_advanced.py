import csv
import math
from types import SimpleNamespace

import pytest

from bbsim.data.fangraphs_advanced import CORE, discipline_prior, fit_priors, rate, read_rows
from bbsim.model.player import Player
from bbsim.engine.settings import SimSettings


def test_rate_parsing():
    assert rate("22.3%") == pytest.approx(.223)
    assert rate(".223") == pytest.approx(.223)
    assert rate("nan") is None
    assert rate("-3%") is None


def test_opt_in_and_serialization():
    p = Player(123, "Example")
    p.fg_advanced["bat"] = {"n": 300, "prior": {"K": .3}}
    p = Player.from_dict(p.to_dict())
    assert discipline_prior(p, "bat", "K", .2, 1, 0) == .2
    assert discipline_prior(p, "bat", "K", .2, 1, 1) == pytest.approx(.2 + .1 * 2/3)
    assert discipline_prior(p, "pit", "K", .2, 1, 1) == .2
    assert discipline_prior(p, "bat", "HR", .04, 1, 1) == .04
    assert SimSettings.from_dict({}).fg_discipline_weight == 0


def test_fit_predictive_synthetic():
    rows = {}
    for i in range(120):
        x = .05 + i * .002
        m = {k: .5 for k in CORE}
        m["SwStr%"] = x
        m["K"] = .07 + x
        m["BB"] = .09
        rows[i] = {"n": 500, "metrics": m}
    predictions, diag = fit_priors(rows, "bat")
    assert diag["K"]["accepted"]
    assert predictions[0]["K"] < predictions[119]["K"]
    assert diag["K"]["loo_rmse"] < diag["K"]["baseline_rmse"]


def test_import_duplicate_id_rejected(tmp_path):
    p = tmp_path / "bat.csv"
    p.write_text("MLBAMID,PA,SO,BB\n123,300,60,30\n123,100,20,10\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_rows(p, "bat", 2026)

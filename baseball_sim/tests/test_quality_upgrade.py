"""Regression tests for the quality upgrade."""
import numpy as np
import pytest

from bbsim.data.synthetic import synthetic_league
from bbsim.data.fangraphs_advanced import CORE, evaluate_next_season
from bbsim.engine.matchup import calibrate_pa, extra_base_probs, MatchupModel
from bbsim.engine.ratings import Ratings
from bbsim.engine.season import simulate_game
from bbsim.engine.settings import SimSettings


def test_multinomial_calibration():
    p = np.array([[[.20, .08, .01, .03, .68],
                   [.25, .07, .01, .04, .63]]])
    w = np.array([[.6, .4]])
    target = np.array([.23, .08, .01, .035, .645])
    multipliers = calibrate_pa([(p, w)], target)
    q = p * np.array(multipliers + [1.])
    q /= q.sum(axis=-1, keepdims=True)
    assert np.einsum("ijk,ij->k", q, w) == pytest.approx(target, abs=1e-6)


def test_extra_base_probabilities():
    for t in range(4):
        for d in range(3):
            for hard in (0, 1):
                for m in (0., 1., 1e6):
                    p2, p3 = extra_base_probs(t, d, hard, m, m)
                    assert p2 >= 0 and p3 >= 0 and p2 + p3 <= 1 + 1e-12


@pytest.fixture(scope="module")
def league():
    return synthetic_league(6, seed=123)


def test_pitcher_babip_split(league):
    from copy import deepcopy
    lg = deepcopy(league)
    pid = lg.teams["T01"].rotation[0]
    p = lg.players[pid]
    p.pitching["vL"] = {"BF": 800, "AB": 700, "K": 150, "HR": 20, "H": 230, "SF": 0}
    p.pitching["vR"] = {"BF": 800, "AB": 700, "K": 150, "HR": 20, "H": 130, "SF": 0}
    r = Ratings(lg, SimSettings(platoon_mode="observed")).pit(pid)
    assert r.babip["L"] > r.babip["R"]


def test_pitch_counts_and_matchup_accounting(league):
    for seed in range(8):
        game = simulate_game(league, SimSettings(), "T01", "T02", seed=seed, log_events=True)
        for e in game["events"]:
            if e["type"] == "pa":
                assert e["np"] >= {"K": 3, "BB": 4}.get(e["res"], 1)
    R = Ratings(league, SimSettings())
    M = MatchupModel(R)
    b = R.bat(league.teams["T01"].lineup_R[0][0])
    p = R.pit(league.teams["T02"].rotation[0])
    d = M.breakdown(b, p, None)
    assert d["1B"] >= -1e-12
    assert sum(d[k] for k in ("1B", "2B", "3B", "BIP out")) == pytest.approx(d["BIP"])


def test_holdout_does_not_train_on_future():
    train = {}
    for i in range(120):
        m = dict.fromkeys(CORE, .5)
        m["SwStr%"] = .05 + i * .002
        m["K"] = .07 + m["SwStr%"]
        m["BB"] = .09
        train[i] = {"n": 500, "metrics": m}
    from copy import deepcopy
    future = deepcopy(train)
    a = evaluate_next_season(train, future, "bat")
    for row in future.values():
        row["metrics"]["K"] = .4
    b = evaluate_next_season(train, future, "bat")
    assert a["training_models"] == b["training_models"]
    assert a["outcomes"]["K"]["players"] == 120
    assert a["outcomes"]["K"]["weight_grid"] != b["outcomes"]["K"]["weight_grid"]

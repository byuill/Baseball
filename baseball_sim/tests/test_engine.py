import random

import pytest

from bbsim.data.synthetic import synthetic_league, make_batter, make_pitcher, BATTER_ARCHETYPES
from bbsim.engine.combine import combine, combine_binary, log5
from bbsim.engine.matchup import MatchupModel
from bbsim.engine.ratings import Ratings
from bbsim.engine.season import simulate_game, simulate_season, simulate_suite, generate_schedule
from bbsim.engine.settings import SimSettings, COMBINE_METHODS, PRESETS, preset
from bbsim.engine.results import batting_table, pitching_table, team_table, suite_table, format_box
from bbsim.model.depth import validate_team
from bbsim.model.league import League
from bbsim.model.park import Park


@pytest.fixture(scope="module")
def lg():
    return synthetic_league(12, seed=3)


# ----------------------------------------------------------------- combination methods
@pytest.mark.parametrize("method", COMBINE_METHODS)
def test_combine_normalised(method):
    b, p, l = [0.2, 0.1, 0.7], [0.3, 0.05, 0.65], [0.22, 0.08, 0.70]
    v = combine(b, p, l, method, 0.6)
    assert abs(sum(v) - 1) < 1e-12 and all(x >= 0 for x in v)


def test_odds_ratio_identities():
    l = [0.22, 0.08, 0.7]
    # league-average pitcher returns the batter, and vice versa
    b = [0.3, 0.1, 0.6]
    assert combine(b, l, l) == pytest.approx(b)
    assert combine(l, b, l) == pytest.approx(b)
    # binary case equals Bill James' Log5
    assert combine_binary(0.3, 0.25, 0.26) == pytest.approx(log5(0.3, 0.25, 0.26))


def test_weighted_and_extremes():
    b, p, l = [0.4, 0.6], [0.2, 0.8], [0.3, 0.7]
    assert combine(b, p, l, "weighted", 1.0) == pytest.approx(b)
    assert combine(b, p, l, "weighted", 0.0) == pytest.approx(p)
    assert combine(b, p, l, "average") == pytest.approx([0.3, 0.7])
    assert combine(b, p, l, "league") == pytest.approx(l)


# ----------------------------------------------------------------- ratings
def test_regression_and_priors(lg):
    p = make_batter(-1, "Tiny Sample", {"HR%": 0.10}, pa=10, lg=lg.lg)
    lg.players[p.id] = p
    raw = Ratings(lg, SimSettings(regression_scale=0.0, platoon_mode="none", neutralize_home_park=False,
                                  regression_target="league")).bat(-1)
    reg = Ratings(lg, SimSettings(regression_scale=1.0, platoon_mode="none", neutralize_home_park=False,
                                  regression_target="league")).bat(-1)
    lg_hr = lg.lg["pa"]["HR"]
    assert raw.pa["R"][3] == pytest.approx(0.10, rel=0.05)
    assert abs(reg.pa["R"][3] - lg_hr) < abs(raw.pa["R"][3] - lg_hr)
    assert raw.pa["L"] == raw.pa["R"]                                  # no platoon
    del lg.players[-1]


def test_platoon_direction(lg):
    p = make_batter(-2, "Lefty", {}, pa=3000, bats="L", lg=lg.lg)
    lg.players[p.id] = p
    r = Ratings(lg, SimSettings(platoon_mode="league"))
    b = r.bat(-2)
    if lg.lg.get("platoon"):
        assert b.pa["L"][0] >= b.pa["R"][0] * 0.95
    assert sum(b.pa["L"]) == pytest.approx(1.0)
    del lg.players[-2]


def test_talent_sampling_varies(lg):
    pid = lg.teams["T01"].lineup_R[0][0]
    a = Ratings(lg, SimSettings(talent_sampling=True), seed=1).bat(pid).pa["R"]
    b = Ratings(lg, SimSettings(talent_sampling=True), seed=2).bat(pid).pa["R"]
    assert a != b


# ----------------------------------------------------------------- matchup / park
def test_park_hr_effect(lg):
    R = Ratings(lg, SimSettings())
    M = MatchupModel(R)
    b = R.bat(lg.teams["T01"].lineup_R[0][0])
    p = R.pit(lg.teams["T02"].rotation[0])
    hi = Park(id=1, name="bandbox", factors={s: {"hr": 150.0} for s in ("All", "L", "R")})
    lo = Park(id=2, name="canyon", factors={s: {"hr": 60.0} for s in ("All", "L", "R")})
    assert M.matchup(b, p, hi, False).probs[3] > M.matchup(b, p, lo, False).probs[3]
    d = M.breakdown(b, p, None)
    assert sum(d[k] for k in ("K", "BB", "HBP", "HR", "BIP")) == pytest.approx(1.0)
    assert d["1B"] + d["2B"] + d["3B"] + d["BIP out"] == pytest.approx(d["BIP"])


def test_defense_reduces_hits(lg):
    R = Ratings(lg, SimSettings())
    M = MatchupModel(R)
    b = R.bat(lg.teams["T01"].lineup_R[0][0])
    p = R.pit(lg.teams["T02"].rotation[0])
    good = M.breakdown(b, p, None, fielding_srd=0.04)["model BABIP"]
    bad = M.breakdown(b, p, None, fielding_srd=-0.04)["model BABIP"]
    assert good < bad


# ----------------------------------------------------------------- games
def _check_game(res):
    for side in ("away", "home"):
        runs = res[f"{side}_runs"]
        assert sum(v for v in res["line"][side] if v is not None) == runs
        assert sum(l["R"] for l in res["bat"][side].values()) == runs
        other = "home" if side == "away" else "away"
        pit = res["pit"][other]
        assert sum(l["R"] for l in pit.values()) == runs
        assert all(l["ER"] <= l["R"] for l in pit.values())
        hits = sum(l["H"] for l in res["bat"][side].values())
        assert hits == res[f"{side}_hits"] == sum(l["H"] for l in pit.values())
        for l in res["bat"][side].values():
            assert l["PA"] >= l["AB"] + l["BB"] + l["HBP"] + l["SF"]
    outs_home = sum(l["OUTS"] for l in res["pit"]["home"].values())
    n_full = len([v for v in res["line"]["away"]])
    assert outs_home == 3 * n_full          # away always bats a full 3 outs each inning
    if not res["tie"]:
        assert res["away_runs"] != res["home_runs"]
        w = sum(l["W"] for s in ("away", "home") for l in res["pit"][s].values())
        lo = sum(l["L"] for s in ("away", "home") for l in res["pit"][s].values())
        assert w == 1 and lo == 1


def test_many_games_invariants(lg):
    s = SimSettings(log_pbp=True)
    for seed in range(40):
        res = simulate_game(lg, s, "T01", "T02", seed=seed)
        _check_game(res)
        assert res["pbp"]


def test_seeded_reproducibility(lg):
    a = simulate_game(lg, SimSettings(), "T03", "T04", seed=99)
    b = simulate_game(lg, SimSettings(), "T03", "T04", seed=99)
    assert a["line"] == b["line"] and a["bat"] == b["bat"]


@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_run(lg, name):
    res = simulate_game(lg, preset(name), "T05", "T06", seed=5)
    _check_game(res)


def test_season_and_tables(lg):
    s = SimSettings(log_batted_balls=True)
    sched = generate_schedule(lg, random.Random(1), games_per_team=40)
    res = simulate_season(lg, s, seed=4, schedule=sched, keep_lines=True)
    st = res["standings"]
    assert sum(v["W"] for v in st.values()) + sum(v["T"] for v in st.values()) // 2 == len(res["games"])
    for g in res["games"]:
        pass
    bt, pt = batting_table([res], lg), pitching_table([res], lg)
    assert not bt.empty and not pt.empty
    tt = team_table([res], lg)
    assert len(tt) == len(lg.teams)
    assert res["batted_balls"]
    # league environment in the right neighbourhood of the inputs
    pa = bt["PA"].sum()
    assert 0.15 < bt["K"].sum() / pa < 0.30
    assert 0.18 < bt["H"].sum() / bt["AB"].sum() < 0.32


def test_suite(lg):
    items = [{"away": "T01", "home": "T02", "games": 6}, {"away": "T03", "home": "T04", "games": 4, "park": 0}]
    res = simulate_suite(lg, SimSettings(), items, seed=2)
    assert len(res["games"]) == 10
    tab = suite_table([res], lg)
    assert list(tab["Games"]) == [6, 4]
    assert "R  H  E" in format_box(res["last_game"], lg)


# ----------------------------------------------------------------- league editing
def test_save_load_trade_roundtrip(lg, tmp_path):
    lg2 = League.from_dict(lg.to_dict())
    a, b = lg2.teams["T01"], lg2.teams["T02"]
    pa, pb = a.roster[0], b.roster[0]
    lg2.trade("T01", [pa], "T02", [pb])
    assert pa in lg2.teams["T02"].roster and pb in lg2.teams["T01"].roster
    syn = make_batter(lg2.next_synthetic_id(), "Synth Slugger", BATTER_ARCHETYPES["Elite slugger"], pa=600,
                      positions={"1B": {"srd": 0.0}}, lg=lg2.lg)
    lg2.add_player(syn, "T01")
    syn_p = make_pitcher(lg2.next_synthetic_id(), "Synth Ace", {"K%": 0.32}, lg=lg2.lg)
    lg2.add_player(syn_p, "T01")
    path = lg2.save(tmp_path / "x.json.gz")
    lg3 = League.load(path)
    assert syn.id in lg3.teams["T01"].roster and lg3.players[syn.id].synthetic
    from bbsim.model.depth import build_depth
    build_depth(lg3.teams["T01"], lg3)
    assert validate_team(lg3.teams["T01"], lg3) == []
    res = simulate_game(lg3, SimSettings(), "T01", "T02", seed=1)
    _check_game(res)

"""Regression checks for validation-driven improvements."""
from copy import deepcopy
import pytest
from bbsim.data.deployment import parse_side, validate_deployment
from bbsim.data.synthetic import synthetic_league
from bbsim.engine.ratings import odds_adjust, center_split_k, flyball_hr_prior
from bbsim.engine.season import Simulator, simulate_season
from bbsim.engine.settings import SimSettings
from bbsim.model.constants import LINEUP_POS


def test_split_center_preserves_k_and_distribution():
    rates={"L":[.20,.1,.01,.03,.66],"R":[.30,.08,.01,.03,.58]}
    weights={"L":30,"R":70}
    out=center_split_k(rates,.25,weights)
    assert .3*out["L"][0]+.7*out["R"][0]==pytest.approx(.25,abs=1e-8)
    assert out["R"][0]>out["L"][0]
    for v in out.values():
        assert sum(v)==pytest.approx(1)
        assert all(x>=0 for x in v)
    assert center_split_k(rates,.25,{"L":0,"R":0})==rates


def test_flyball_prior_uses_exposure_and_missing_falls_back():
    counts={"BF":600,"K":150,"BB":50,"HBP":5,"HR":20}
    lg=[.22,.08,.01,.03,.66]
    low=flyball_hr_prior({"n":395,"fb":.18},counts,lg,.30)
    high=flyball_hr_prior({"n":395,"fb":.45},counts,lg,.30)
    assert 0<low<high<.2
    assert flyball_hr_prior({},counts,lg,.30) is None
    assert flyball_hr_prior({"n":20,"fb":.3},{},lg,.30) is None


def test_steal_log_odds_adjustment():
    assert odds_adjust(.78,0)==pytest.approx(.78)
    assert .35<odds_adjust(.78,-.1)<.78
    assert odds_adjust(.78,.1)>.78


def test_parse_starting_lineup_ignores_substitutes_and_scores():
    players={f"ID{i}":{"person":{"id":i},"battingOrder":str(i*100),
                       "allPositions":[{"abbreviation":pos}]} for i,pos in enumerate(LINEUP_POS,1)}
    players["ID99"]={"person":{"id":99},"battingOrder":"101","position":{"abbreviation":"LF"}}
    d=parse_side({"players":players,"pitchers":[100,101],"bullpen":[102,103],
                  "teamStats":{"batting":{"runs":99}}})
    assert d["starter"]==100
    assert d["lineup"]==list(zip(range(1,10),LINEUP_POS))
    assert d["bullpen"]==[101,102,103]
    assert "score" not in d


def test_historical_game_deployment_overrides_only_when_enabled():
    lg=synthetic_league(4,seed=91)
    teams=list(lg.teams)
    a,h=teams[:2]
    d={}
    for side,abbr in (("away",a),("home",h)):
        t=lg.teams[abbr]
        lineup=list(reversed(t.lineup_R))
        d[side]={"lineup":lineup,"starter":t.rotation[-1],
                 "bullpen":list(dict.fromkeys(t.bullpen+([t.closer] if t.closer else [])))}
    validate_deployment(d,lg)
    game=Simulator(lg,SimSettings(),seed=123).play(a,h,deployment=d,log_events=True)
    assert game["away_sp"]==d["away"]["starter"]
    assert game["home_sp"]==d["home"]["starter"]
    first=next(e for e in game["events"] if e["type"]=="pa")
    assert first["batter"]==d["away"]["lineup"][0][0]
    bad=deepcopy(d)
    bad["away"]["lineup"][0]=(999999999,"DH")
    with pytest.raises(ValueError):
        validate_deployment(bad,lg)
    s=SimSettings(historical_deployment=False)
    g1=Simulator(lg,s,seed=222).play(a,h,deployment=d)
    g2=Simulator(lg,s,seed=222).play(a,h)
    assert g1==g2

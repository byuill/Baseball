"""Projections (FanGraphs CSV/JSON) and minor-league translation (MLE) tests. No network access needed."""
import json

import pytest

from bbsim import paths
from bbsim.data import minors, projections as pj
from bbsim.data.synthetic import synthetic_league
from bbsim.engine.ratings import Ratings
from bbsim.engine.settings import SimSettings

BAT_CSV = ('﻿"Name","Team","G","PA","AB","H","2B","3B","HR","R","RBI","BB","SO","HBP","SF","SB","CS",'
           '"AVG","wOBA","PlayerId","MLBAMID"\n'
           '"{name}","{team}","150","600","520","140","30","2","35","90","100","70","100","5","4","10","3",'
           '".269",".390","19755","{mid}"\n'
           '"Unknown Prospect","- - -","20","80","72","17","3","0","2","9","8","6","25","1","1","2","1",'
           '".236",".290","sa999","999999"\n')
PIT_CSV = ('"Name","Team","W","L","ERA","G","GS","IP","TBF","H","HR","BB","SO","HBP","FIP","PlayerId","MLBAMID"\n'
           '"{name}","{team}","12","8","3.10","31","31","185.2","760","150","18","45","220","7","3.05","1","{mid}"\n')


@pytest.fixture()
def lg():
    return synthetic_league(6, seed=9)


def _hitter(lg):
    return max((p for p in lg.players.values() if p.pos not in ("P", "TWP")), key=lambda p: p.pa)


def _pitcher(lg):
    return max((p for p in lg.players.values() if p.pos == "P"), key=lambda p: p.bf)


def test_parse_fangraphs_csv(tmp_path, lg):
    h = _hitter(lg)
    f = tmp_path / "steamer_bat.csv"
    f.write_text(BAT_CSV.format(name=h.name, team="KCR", mid=h.id), encoding="utf-8")
    kind, rows = pj.load_projection_file(f)
    assert kind == "bat" and len(rows) == 2
    r = rows[0]
    assert r["mlbam"] == h.id and r["team"] == "KC" and r["K"] == 100 and r["1B"] == 140 - 30 - 2 - 35
    assert rows[1]["team"] == ""
    p = _pitcher(lg)
    f2 = tmp_path / "steamer_pit.csv"
    f2.write_text(PIT_CSV.format(name=p.name, team="NYY", mid=p.id))
    kind, rows = pj.load_projection_file(f2)
    assert kind == "pit" and rows[0]["BF"] == 760 and rows[0]["IP"] == pytest.approx(185.2)


def test_parse_api_json(tmp_path):
    data = [{"PlayerName": "<a href='x'>José Ramírez</a>", "Team": "CLE", "xMLBAMID": 608070, "PA": 650,
             "AB": 570, "H": 160, "2B": 35, "3B": 3, "HR": 30, "BB": 65, "SO": 85, "HBP": 5, "SF": 6, "minpos": "3B"}]
    f = tmp_path / "x.json"
    f.write_text(json.dumps(data))
    kind, rows = pj.load_projection_file(f)
    assert kind == "bat" and rows[0]["name"] == "José Ramírez" and rows[0]["pos"] == "3B"


def test_apply_and_blend(lg):
    h = _hitter(lg)
    R0 = Ratings(lg, SimSettings(talent_source="stats"))
    k_stats = R0.bat(h.id).pa["R"][0]
    # project a very low strikeout rate
    row = {"name": h.name, "mlbam": h.id, "team": "", "PA": 600, "AB": 540, "H": 160, "1B": 110, "2B": 30,
           "3B": 2, "HR": 18, "BB": 50, "K": 30, "HBP": 5, "SF": 5, "SB": 5, "CS": 2}
    st = pj.apply_projections(lg, [row], "bat", "test", log=None)
    assert st["matched"] == 1 and st["by_id"] == 1
    k_proj = Ratings(lg, SimSettings(talent_source="projections")).bat(h.id).pa["R"][0]
    k_blend = Ratings(lg, SimSettings(talent_source="blend", projection_weight=0.5)).bat(h.id).pa["R"][0]
    k_off = Ratings(lg, SimSettings(talent_source="stats")).bat(h.id).pa["R"][0]
    assert k_off == pytest.approx(k_stats)
    assert k_proj < k_blend < k_stats
    pj.clear_projections(lg)
    assert not h.proj


def test_name_matching_and_add_missing(lg, monkeypatch):
    h = _hitter(lg)
    h.name = "José Ramírez Jr."
    row = {"name": "Jose Ramirez", "mlbam": None, "team": "", "PA": 500, "AB": 450, "H": 120, "1B": 80,
           "2B": 20, "3B": 2, "HR": 18, "BB": 40, "K": 90, "HBP": 4}
    new = {"name": "Prospect Guy", "mlbam": 990001, "team": "", "pos": "SS", "PA": 120, "AB": 110, "H": 28,
           "1B": 20, "2B": 5, "3B": 1, "HR": 2, "BB": 8, "K": 30, "HBP": 1}
    tiny = dict(new, name="Tiny Sample", mlbam=990002, PA=10)

    def no_net(*a, **k):
        raise RuntimeError("offline")
    monkeypatch.setattr("bbsim.data.sources.people", no_net)
    st = pj.apply_projections(lg, [row, new, tiny], "bat", "test", add_missing=True, log=None, min_new=50)
    assert st["by_name"] == 1 and st["added"] == 1
    assert lg.players[990001].pos == "SS" and lg.team_of(990001) is None
    assert 990002 not in lg.players
    r = Ratings(lg, SimSettings()).bat(990001)        # rated purely from the projection
    assert 0.15 < r.pa["R"][0] < 0.35


class _Resp:
    def __init__(self, status, body, ctype="text/html", headers=None):
        self.status_code, self.text = status, body
        self.headers = {"content-type": ctype, **(headers or {})}

    def json(self):
        return json.loads(self.text)


def test_fangraphs_challenge_detected(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(403, "<title>Just a moment...</title> cf-chl"))
    with pytest.raises(pj.FanGraphsBlocked) as e:
        pj.fetch_fangraphs("steamer", "bat", refresh=True)
    assert "Export Data" in str(e.value)

    def proxy(*a, **k):
        raise requests.exceptions.ProxyError("CONNECT 403")
    monkeypatch.setattr(requests, "get", proxy)
    with pytest.raises(pj.FanGraphsBlocked):
        pj.fetch_fangraphs("steamer", "bat", refresh=True)
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(200, "[]", "application/json"))
    with pytest.raises(pj.ProjectionsUnavailable):
        pj.fetch_fangraphs("zips", "bat", refresh=True)
    rows = [{"PlayerName": "A B", "xMLBAMID": 1, "PA": 600, "AB": 540, "H": 150, "HR": 20, "SO": 120, "BB": 50}]
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(200, json.dumps(rows), "application/json"))
    assert pj.fetch_fangraphs("steamer", "bat", refresh=True) == rows


def test_mle_translation_direction():
    mlb = {"K": 0.22, "BB": 0.085, "HBP": 0.011, "HR": 0.03, "BABIP": 0.29, "X2B": 0.2, "X3B": 0.02}
    # a hitter exactly average for his AAA league, in a hitter-friendly league
    lg_aaa = {"K": 0.21, "BB": 0.11, "HBP": 0.013, "HR": 0.033, "BABIP": 0.31, "X2B": 0.21, "X3B": 0.02}
    pa = 500
    c = {"PA": pa, "K": 0.21 * pa, "BB": 0.11 * pa, "HBP": 0.013 * pa, "HR": 0.033 * pa, "SF": 4, "SH": 0}
    c["AB"] = pa - c["BB"] - c["HBP"] - 4
    bip = c["AB"] - c["K"] - c["HR"] + 4
    nh = 0.31 * bip
    c.update({"H": nh + c["HR"], "2B": 0.21 * nh, "3B": 0.02 * nh})
    t = minors.translate(c, "AAA", lg_aaa, mlb, pitcher=False, weight=1.0)
    gap = minors.LEVEL_GAP["AAA"]
    assert t["K"] / pa == pytest.approx(mlb["K"] * gap["K"], rel=1e-6)
    assert t["HR"] / pa == pytest.approx(mlb["HR"] * gap["HR"], rel=1e-6)
    assert t["BB"] / pa < mlb["BB"]
    tp = minors.translate(dict(c, BF=pa), "AA", lg_aaa, mlb, pitcher=True, weight=0.5)
    assert tp["BF"] == pa * 0.5 and tp["K"] / tp["BF"] > mlb["K"] * 0.8 - 1e-9 and tp["HR"] / tp["BF"] > mlb["HR"]


def test_attach_minors_from_cache(lg):
    rookie = _hitter(lg)
    rookie.batting = {}
    # fake cached Triple-A file: the rookie dominates an otherwise average league
    rows = [{"player": {"id": rookie.id}, "league": {"id": 112},
             "stat": {"plateAppearances": 500, "atBats": 440, "hits": 150, "doubles": 35, "triples": 3,
                      "homeRuns": 30, "baseOnBalls": 55, "hitByPitch": 5, "strikeOuts": 80, "sacFlies": 0}}]
    rows += [{"player": {"id": 10_000_000 + i}, "league": {"id": 112},
              "stat": {"plateAppearances": 500, "atBats": 445, "hits": 110, "doubles": 22, "triples": 2,
                       "homeRuns": 14, "baseOnBalls": 48, "hitByPitch": 6, "strikeOuts": 115, "sacFlies": 1}}
             for i in range(20)]
    season = 2031
    d = paths.raw_dir(season)
    (d / "milb_hitting_11.json").write_text(json.dumps({"stats": [{"splits": rows}]}))
    n = minors.attach_minors(lg, {season: 1.0}, log=None)
    assert n == 1 and rookie.mle_bat["PA"] == pytest.approx(500 * minors.LEVEL_WEIGHT["AAA"])
    on = Ratings(lg, SimSettings(use_minors=True)).bat(rookie.id)
    off = Ratings(lg, SimSettings(use_minors=False)).bat(rookie.id)
    assert on.pa["R"][3] > off.pa["R"][3]          # more home runs credited from his AAA power
    assert on.pa["R"][0] < off.pa["R"][0]          # fewer strikeouts


def test_projected_role_for_rookie_pitcher(lg):
    p = _pitcher(lg)
    p.pitching = {}
    pj.apply_projections(lg, [{"name": p.name, "mlbam": p.id, "team": "", "BF": 700, "IP": 165.0, "G": 30,
                               "GS": 30, "H": 150, "HR": 20, "BB": 50, "K": 170, "HBP": 6}], "pit", "t", log=None)
    r = Ratings(lg, SimSettings()).pit(p.id)
    assert r.is_sp and r.stamina > 75

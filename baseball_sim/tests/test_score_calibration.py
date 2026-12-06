"""QA for recommended GUI defaults and optional score calibration."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from bbsim.data.synthetic import synthetic_league
from bbsim.engine.settings import gui_defaults, SimSettings
from bbsim.engine.score_calibration import (CENTER,LOW,HIGH,NAMES,score_draws,settings_for,
    surrogate_candidate,fit,apply_report)
from bbsim.engine.ratings import Ratings
from bbsim.engine.matchup import MatchupModel
from bbsim.engine.season import simulate_game

def test_recommended_defaults_and_fallback():
    lg=synthetic_league(4,seed=8)
    base,msg=gui_defaults(lg)
    assert base.talent_source=="stats" and not base.projected_playing_time
    assert not base.stochastic_availability and not base.action_calibration
    lg.meta["historical_forecast"]={"target":lg.season,"through":lg.season-1}
    for p in lg.players.values():
        for kind,n in (("bat","PA"),("pit","BF")):
            p.proj[kind]={n:300}
            p.proj.setdefault("provenance",{})[kind]={"target":lg.season}
    s,msg=gui_defaults(lg)
    assert s.talent_source=="projections" and s.projected_playing_time and s.stochastic_availability
    lg.meta["historical_forecast"]["target"]-=1
    assert gui_defaults(lg)[0].talent_source=="stats"

def test_gui_updates_defaults_but_preserves_manual_settings():
    from PySide6.QtWidgets import QApplication
    from bbsim.gui.common import AppState
    from bbsim.gui.settings_tab import SettingsTab
    app=QApplication.instance() or QApplication([])
    state=AppState();tab=SettingsTab(state)
    lg=synthetic_league(4,seed=9)
    state.set_league(lg)
    assert state.automatic_defaults
    assert tab.widgets["talent_source"][1].currentData()=="stats"
    tab.widgets["steal_mult"][1].setValue(.81)
    assert not state.automatic_defaults
    state.set_league(lg)
    assert state.settings.steal_mult==pytest.approx(.81)
    state.use_gui_defaults()
    assert state.automatic_defaults and state.settings.steal_mult==1.
    tab.close()

def test_score_crps_and_surrogate():
    observed=np.array([[2,4]])
    draws=np.array([[[1,3]],[[3,5]]])
    s=score_draws(draws,observed)
    assert s["crps"]==pytest.approx(.5)
    assert s["rmse"]==pytest.approx(0)
    rng=np.random.default_rng(1)
    points=rng.uniform(LOW,HIGH,size=(12,len(NAMES)))
    x=surrogate_candidate(points,np.sum((points-CENTER)**2,axis=1),rng)
    assert np.all(x>=LOW) and np.all(x<=HIGH)

def test_action_weights_change_probabilities_not_score_accounting():
    lg=synthetic_league(4,seed=10)
    a,b=list(lg.teams)[:2]
    base=SimSettings()
    pid=lg.teams[a].lineup_R[0][0]
    sp=lg.teams[b].rotation[0]
    R=Ratings(lg,base);M=MatchupModel(R)
    p=M.matchup(R.bat(pid),R.pit(sp),None,False)
    x=CENTER.copy();x[2]=1.3
    s=settings_for(base,x)
    R2=Ratings(lg,s);M2=MatchupModel(R2)
    q=M2.matchup(R2.bat(pid),R2.pit(sp),None,False)
    assert q.probs[3]>p.probs[3]
    assert sum(q.probs)==pytest.approx(1)
    game=simulate_game(lg,s,a,b,seed=123)
    assert sum(c["R"] for side in game["bat"].values() for c in side.values())==game["away_runs"]+game["home_runs"]

def test_optimizer_validation_gate(monkeypatch):
    import bbsim.engine.score_calibration as m
    lg=synthetic_league(4,seed=5)
    train=[SimpleNamespace(year=y,league=lg) for y in (2022,2023)]
    valid=[SimpleNamespace(year=2024,league=lg)]
    calls=[]
    def evaluate(samples,x,reps,cancelled):
        calls.append([s.year for s in samples])
        loss=1-float(np.linalg.norm(x-CENTER))*.1
        return {"mean":{"loss":loss,"crps":loss,"rmse":loss,"action_error":.01},"seasons":[]}
    monkeypatch.setattr(m,"evaluate",evaluate)
    report=fit(train,valid,candidates=8,reps=2)
    assert report["accepted"]
    assert calls[:-2]==[[2022,2023]]*8 and calls[-2:]==[[2024]]*2
    base,_=gui_defaults(lg)
    assert apply_report(base,report).action_calibration
    with pytest.raises(ValueError,match="different base"):
        apply_report(base.copy(steal_mult=.6),report)
    report["accepted"]=False
    with pytest.raises(ValueError,match="passed"):
        apply_report(base,report)


def test_real_engine_calibration_evaluation():
    from bbsim.engine.score_calibration import Sample, evaluate, ACTION_KEYS
    lg=synthetic_league(4,seed=11)
    a,b=list(lg.teams)[:2]
    schedule=[{"date":f"2026-04-{i+1:02d}","away":a,"home":b,"park":lg.teams[b].venue_id}
              for i in range(5)]
    actions=dict(zip(ACTION_KEYS,[.22,.08,.03,.29,1.5,.14,.7,.2,.65]))
    sample=Sample(lg,2026,schedule,np.array([[3,4]]*len(schedule)),actions)
    before=deepcopy(lg.to_dict())
    first=evaluate([sample],CENTER,2)
    second=evaluate([sample],CENTER,2)
    assert first==second and lg.to_dict()==before
    assert np.isfinite(first["mean"]["loss"])
    assert set(first["seasons"][0]["rates"])==set(ACTION_KEYS)

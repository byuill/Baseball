"""Offscreen smoke test of every GUI tab on a small synthetic league (skipped if Qt is unavailable)."""
import random

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

from bbsim.data.synthetic import synthetic_league  # noqa: E402
from bbsim.engine.runner import RunConfig, run  # noqa: E402
from bbsim.engine.season import generate_schedule  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def win(qapp, monkeypatch):
    boxes = []
    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(QtWidgets.QMessageBox, kind, lambda *a, k=kind, **kw: boxes.append((k, a[1:3])) or 0)
    from bbsim.gui.app import MainWindow
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("Custom Test Park", True))
    monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", lambda *a, **k: (a[3][0], True))
    w = MainWindow(autoload=False)
    lg = synthetic_league(6, seed=5)
    lg.schedule = generate_schedule(lg, random.Random(1), 20)
    w.app.set_league(lg)
    w.boxes = boxes
    yield w
    w.app.dirty = False
    w.close()


def test_tabs_and_explorers(win):
    lg = win.app.league
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
    assert win.teams.table.df().shape[0] == len(lg.teams[sorted(lg.teams)[0]].roster)
    win.players.search.setText("")
    win.players.refresh()
    assert win.players.table.df().shape[0] > 100
    from bbsim.gui.player_view import PlayerDialog
    for pid in list(lg.players)[:3]:
        PlayerDialog(win.app, pid).close()
    win.teams.apply()          # re-saving the auto depth chart must not raise
    assert not [b for b in win.boxes if b[0] == "critical"]


def test_roster_editing(win):
    lg = win.app.league
    a, b = sorted(lg.teams)[:2]
    pa = lg.teams[a].roster[0]
    pb = lg.teams[b].roster[0]
    lg.trade(a, [pa], b, [pb])
    win.roster._after([a, b])
    assert lg.team_of(pa) == b and lg.team_of(pb) == a
    from bbsim.gui.roster_tab import SyntheticDialog
    dlg = SyntheticDialog(win.app, pa)
    dlg.name.setText("Test Slugger")
    p, team, active, _ = dlg.result_player()
    lg.add_player(p, a, True)
    win.roster._after([a])
    assert p.id < 0 and lg.team_of(p.id) == a and win.app.dirty


def test_lab_and_parks(win):
    lab = win.lab
    lab.analyze()
    df = lab.methods.df()
    assert len(df) == 3 + 7
    probs = df.iloc[3:][["K", "BB", "HBP", "HR", "1B", "2B", "3B", "BIP out"]].sum(axis=1)
    assert ((probs - 1).abs() < 1e-6).all()
    lab.lineup_team.setCurrentIndex(0)
    lab.vs_lineup()
    assert len(lab.lineup.df()) == 10
    n = len(win.app.league.parks)
    win.parks.new_park()
    assert len(win.app.league.parks) == n + 1
    park = win.parks.park()
    assert park.custom and park.name == "Custom Test Park"
    win.parks.spins[("All", "hr")].setValue(130)
    win.parks.save()
    assert park.factors["All"]["hr"] == 130.0
    win.parks.assign()
    assert win.app.league.teams[sorted(win.app.league.teams)[0]].venue_id == park.id


def test_settings_tab_roundtrip(win):
    st = win.settings
    st.preset.setCurrentIndex(2)
    from bbsim.engine.settings import preset
    st.load_settings(preset(st.preset.currentText()))
    assert win.app.settings.pa_method == "average"
    st.load_settings(win.app.settings.copy(pa_method="odds_ratio"))
    assert win.app.settings.pa_method == "odds_ratio"


@pytest.mark.parametrize("mode", ["game", "suite", "season"])
def test_results_views(win, mode):
    lg = win.app.league
    a, b = sorted(lg.teams)[:2]
    cfg = RunConfig(mode=mode, replicates=2 if mode != "game" else 1, seed=3, save=False, away=a, home=b,
                    items=[{"away": a, "home": b, "games": 5, "label": "x"}])
    res = run(lg, win.app.settings.copy(log_batted_balls=True), cfg)
    win.app.results_ready.emit(res)
    rt = win.results
    assert rt.bat.table.df().shape[0] > 0
    for i in range(rt.chart.count()):
        rt.chart.setCurrentIndex(i)
        rt.draw_chart()
    if mode == "game":
        assert "W:" in rt.box.toPlainText() or "Tie" in rt.box.toPlainText()
        assert rt.b_watch.isEnabled()
        w = rt.watch()
        assert w is not None and w.viewer.playing
        w.viewer.advance(400)
        w.close()
    else:
        assert not rt.b_watch.isEnabled()
    if mode == "suite":
        assert rt.suite.table.df()["Games"].iloc[0] == 10

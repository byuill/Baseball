"""Pixel Park retro viewer: it replays every event of a game and draws a sane picture (runs offscreen)."""
import random

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

from bbsim.data.synthetic import synthetic_league  # noqa: E402
from bbsim.engine.season import simulate_game  # noqa: E402
from bbsim.engine.settings import SimSettings  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def lg():
    return synthetic_league(6, seed=13)


@pytest.fixture(scope="module")
def game(lg):
    return simulate_game(lg, SimSettings(), "T01", "T02", seed=11)


def test_pitch_sequences_are_legal(qapp, lg, game):
    from bbsim.gui.retro_viewer import RetroViewer
    v = RetroViewer(game, lg)
    pa = next(i for i, e in enumerate(v.events) if e["type"] == "pa")
    from bbsim.gui.retro_viewer import Play
    pl = Play(v, pa)
    rng = random.Random(1)
    for _ in range(300):
        res = rng.choice(["K", "BB", "HBP", "HR", "1B", "OUT"])
        seq = pl.pitch_sequence(rng.randint(1, 12), res)
        for kind, b, s in seq[:-1]:
            assert b <= 3 and s <= 2
        kind, b, s = seq[-1]
        if res == "K":
            assert (kind, s) == ("S", 3) and b <= 3
        elif res == "BB":
            assert (kind, b) == ("B", 4) and s <= 2
        else:
            assert kind == "X" and b <= 3 and s <= 2


def test_viewer_plays_whole_game(qapp, lg, game):
    from bbsim.gui.retro_viewer import RetroViewerWindow, W, H
    w = RetroViewerWindow(game, lg, autoplay=False)
    v = w.viewer
    assert v.list.count() == len(v.events)
    # final line score equals the game's
    end = v.state0[-1]
    assert sum(end["away_line"]) == game["away_runs"] and sum(end["home_line"]) == game["home_runs"]
    assert end["he"]["away"][0] == game["away_hits"] and end["he"]["home"][0] == game["home_hits"]
    seen = set()
    for i, e in enumerate(v.events):
        v.jump(i)
        pl = v.play
        assert pl.length > 0
        for f in range(0, int(pl.length), 7):
            img = v.render_frame(f)
        seen.add(e.get("res") or e["type"])
        # every runner who scores reaches home within the animation
        assert pl.scored_by(int(pl.length)) >= sum(1 for r in pl.runners if r["u1"] >= 4 and r["vanish"] is None)
    assert {"half", "final", "pa"} <= seen | {"pa"}
    assert img.width() == W and img.height() == H
    colors = {img.pixel(x, y) for x in range(0, W, 7) for y in range(0, H, 7)}
    assert len(colors) > 20
    # transport: playing advances through events and stops at the end
    v.jump(0)
    v.toggle()
    v.speed = 16.0
    for _ in range(5000):
        v.tick()
        if not v.playing:
            break
    assert v.idx == len(v.events) - 1 and not v.playing
    w.close()


def test_saved_game_json_replays(qapp, lg, game, tmp_path):
    import json
    from bbsim.gui.retro_viewer import open_viewer
    f = tmp_path / "game.json"
    f.write_text(json.dumps(game, default=str))
    w = open_viewer(json.loads(f.read_text()), lg, autoplay=False)
    assert w is not None
    w.viewer.jump(len(w.viewer.events) - 1)
    w.close()
    assert open_viewer({"away": "A", "home": "B", "events": []}, lg) is None

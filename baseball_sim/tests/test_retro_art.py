"""Additional visual QA for Pixel Park; uses the existing synthetic game fixture."""
import numpy as np
import pytest

from PySide6.QtWidgets import QApplication
from bbsim.data.synthetic import synthetic_league
from bbsim.engine.season import simulate_game
from bbsim.engine.settings import SimSettings
from bbsim.gui.retro_art import PALETTE, POSES, curved_base
from bbsim.gui import retro_viewer as g


@pytest.fixture(scope="module")
def viewer():
    app = QApplication.instance() or QApplication([])
    lg = synthetic_league(6, seed=13)
    game = simulate_game(lg, SimSettings(), "T01", "T02", seed=11)
    v = g.RetroViewer(game, lg)
    yield v
    v.timer.stop()
    v.close()


def colors(img):
    return {img.pixelColor(x, y).getRgb()[:3]
            for x in range(img.width()) for y in range(img.height())}


def test_sprite_geometry():
    assert len(PALETTE) == len(set(PALETTE)) <= 64
    for maps in POSES.values():
        for rows in maps:
            assert len(rows) == 15
            assert all(len(row) == 13 for row in rows)
            assert set("".join(rows)) <= set(".ojshpqg")
    for u in range(5):
        assert curved_base(u, g) == pytest.approx(g.BASES[u])


def test_frame_palette_and_seek(viewer):
    v = viewer
    indices = [0, len(v.events)//2, len(v.events)-1]
    for night in (False, True):
        v.night_box.setChecked(night)
        for i in indices:
            v.jump(i)
            f = v.play.length//2
            img = v.render_frame(f)
            expected = bytes(img.constBits())
            assert colors(img) <= set(PALETTE)
            v.jump((i+1) % len(v.events))
            v.jump(i)
            assert bytes(v.render_frame(f).constBits()) == expected
    v.night_box.setChecked(False)
    v.jump(0)
    day = bytes(v.render_frame(0).constBits())
    v.night_box.setChecked(True)
    assert bytes(v.render_frame(0).constBits()) != day
    v.night_box.setChecked(False)
    assert bytes(v.render_frame(0).constBits()) == day


def test_controls(viewer):
    v = viewer
    v.jump(0)
    v.advance(3)
    assert v.frame_progress.value() == 3
    v.scale_box.setCurrentIndex(2)
    assert v.pixel_scale == 2
    v.scale_box.setCurrentIndex(0)
    assert v.pixel_scale == 0

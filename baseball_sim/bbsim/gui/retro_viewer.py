"""Pixel Park: an animated, 1980s-style replay of a simulated game.

The viewer replays the structured event log that :class:`bbsim.engine.game.Game` writes for single games
(``res["events"]``). Every plate appearance, steal, wild pitch, pitching change and inning is turned into a
short animation on a 320 x 224 pixel framebuffer, which is scaled up with hard pixel edges (and optional
scanlines). The scoreboard, outs, bases, pitch counts and every result come from the simulation itself. The
ball-and-strike sequence, the exact landing spot and the throws are cosmetic: the engine resolves a plate
appearance in one step, so the viewer draws a pitch sequence consistent with the PA's simulated pitch count
and result.

The look is an original design in the spirit of 8-bit sports games (own palette, sprites and font).
"""
from __future__ import annotations

import math
import random
import zlib
from typing import Optional

from PySide6.QtCore import QPointF, QRect, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPolygonF, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QPushButton, QSizePolicy, QSplitter, QVBoxLayout, QWidget)

from .retro_font import PixelFont, ascii_upper, CW

# ----------------------------------------------------------------------------- geometry & palette
W, H = 320, 224
HUD_H = 34
TICK_Y = 198
CX, HOME_SY = 160.0, 186.0
SX, SY, PERSP, SZ = 0.52, 0.34, 1500.0, 0.30
FPS = 30
PITCH_F = 15          # frames per pitch
FPB = 30              # frames per base for a running batter/runner
WALL_PX = 8

BLACK = (0, 0, 0)
WHITE = (250, 250, 250)
AMBER = (255, 184, 0)
YELLOW = (252, 228, 60)
RED = (232, 52, 44)
GREEN_L = (70, 230, 90)
CYAN = (90, 220, 236)
GRAY = (140, 140, 150)
DARK = (22, 22, 40)
SKIN = (238, 184, 136)
GRASS_A = (38, 146, 54)
GRASS_B = (54, 166, 66)
DIRT = (204, 142, 80)
DIRT_D = (176, 116, 62)
TRACK = (170, 110, 60)
WALL = (18, 84, 46)
TEAM_COLORS = [(214, 38, 46), (36, 74, 196), (242, 140, 10), (0, 150, 140), (124, 52, 176), (30, 30, 36),
               (140, 26, 44), (230, 196, 0), (70, 150, 236), (96, 96, 104), (0, 110, 60), (236, 92, 150)]
CROWD = [(200, 60, 60), (60, 90, 200), (230, 210, 80), (240, 240, 240), (90, 180, 90), (230, 130, 40),
         (160, 80, 170), (90, 200, 210)]

BASES = [(0.0, 0.0), (63.64, 63.64), (0.0, 127.28), (-63.64, 63.64), (0.0, 0.0)]
FIELD_POS = {"P": (0.0, 58.0), "C": (0.0, -7.0), "1B": (74.0, 92.0), "2B": (34.0, 142.0), "SS": (-36.0, 140.0),
             "3B": (-74.0, 92.0), "LF": (-150.0, 262.0), "CF": (0.0, 312.0), "RF": (150.0, 262.0)}
UMPIRE = (0.0, -13.0)
BANNERS = {"K": "STRIKEOUT!", "BB": "WALK", "HBP": "HIT BY PITCH", "1B": "SINGLE!", "2B": "DOUBLE!",
           "3B": "TRIPLE!", "HR": "HOME RUN!", "E": "ERROR!", "DP": "DOUBLE PLAY!", "FC": "FIELDER'S CHOICE",
           "SF": "SAC FLY!", "OUT": "OUT!"}
SPEEDS = (("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0), ("4x", 4.0), ("8x", 8.0), ("16x", 16.0))


def proj(x: float, y: float, z: float = 0.0):
    """World feet (x: + toward 1B side, y: toward CF, z: up) -> framebuffer pixels."""
    k = 1.0 - y / PERSP
    return CX + x * SX * k, HOME_SY - y * SY - z * SZ


def ray(phi: float, r: float):
    a = math.radians(phi)
    return r * math.sin(a), r * math.cos(a)


def lerp(a, b, t):
    return a + (b - a) * t


def base_xy(u: float):
    u = min(max(u, 0.0), 4.0)
    i = min(int(u), 3)
    t = u - i
    (x0, y0), (x1, y1) = BASES[i], BASES[i + 1]
    return lerp(x0, x1, t), lerp(y0, y1, t)


def ordinal(n: int) -> str:
    return f"{n}{'TH' if 10 <= n % 100 <= 20 else {1: 'ST', 2: 'ND', 3: 'RD'}.get(n % 10, 'TH')}"


def short_name(name: str) -> str:
    parts = ascii_upper(name).replace(".", "").split()
    if not parts:
        return "?"
    s = parts[0] if len(parts) == 1 else f"{parts[0][0]}. {' '.join(parts[1:])}"
    return s[:16]


def team_colors(away: str, home: str):
    ia = zlib.crc32(away.encode()) % len(TEAM_COLORS)
    ih = zlib.crc32(home.encode()) % len(TEAM_COLORS)
    if ih == ia:
        ih = (ih + 3) % len(TEAM_COLORS)
    return TEAM_COLORS[ia], TEAM_COLORS[ih]


def fence_dims(park) -> list:
    dims = (getattr(park, "dims", None) or {}) if park is not None else {}
    keys = ("leftLine", "leftCenter", "center", "rightCenter", "rightLine")
    default = (330, 375, 400, 375, 330)
    out = []
    for k, d in zip(keys, default):
        try:
            v = float(dims.get(k) or d)
        except (TypeError, ValueError):
            v = d
        out.append(min(max(v, 280.0), 440.0))
    return out


def fence_at(dims: list, phi: float) -> float:
    phi = min(max(phi, -45.0), 45.0)
    u = (phi + 45.0) / 22.5
    i = min(int(u), 3)
    return lerp(dims[i], dims[i + 1], u - i)


# ----------------------------------------------------------------------------- background
def render_field(dims: list, seed: int, variant: int = 0) -> QImage:
    """The static ballpark (crowd, wall, grass, dirt, lines, bases) for one park."""
    import numpy as np
    rng = np.random.default_rng(seed * 10 + variant)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    wy = (HOME_SY - ys) / SY
    k = 1.0 - wy / PERSP
    wx = (xs - CX) / (SX * k)
    r = np.hypot(wx, wy)
    phi = np.degrees(np.arctan2(wx, wy))
    ang = np.array([-45.0, -22.5, 0.0, 22.5, 45.0])
    D = np.interp(np.clip(phi, -45, 45), ang, np.array(dims))
    fair = np.abs(phi) <= 45.0
    pole_y = min(dims[0], dims[4]) * math.cos(math.radians(45))
    inside = (fair & (r <= D)) | (~fair & (wy <= pole_y))
    img = np.zeros((H, W, 3), dtype=np.uint8)
    # crowd: rows of seats with spectators
    img[:] = DARK
    seat_rows = (ys.astype(int) % 3) != 2
    people = rng.random((H, W)) < 0.42
    cidx = rng.integers(0, len(CROWD), (H, W))
    pal = (np.array(CROWD, dtype=np.float64) * 0.78).astype(np.uint8)
    mask = seat_rows & people
    img[mask] = pal[cidx[mask]]
    img[~seat_rows] = (40, 40, 64)
    # grass with a diamond mowing pattern
    chk = ((np.floor((wx + wy) / 26) + np.floor((wy - wx) / 26)) % 2) == 0
    img[inside & chk] = GRASS_A
    img[inside & ~chk] = GRASS_B
    # warning track
    img[inside & fair & (r > D - 15)] = TRACK
    # infield dirt, infield grass, mound, home-plate circle
    md = np.hypot(wx, wy - 59.0)
    dirt = inside & (md <= 95.0) & (np.abs(phi) <= 50.0) & (wy > 0)
    inner = (np.abs(wx) + np.abs(wy - 63.64)) <= 57.0
    img[dirt & ~inner] = DIRT
    img[inside & (md <= 9.5)] = DIRT
    img[inside & (np.hypot(wx, wy) <= 13.0)] = DIRT
    img[inside & (md <= 3.0)] = DIRT_D
    # cut-outs around the bases
    for bx, by in BASES[1:4]:
        img[inside & (np.hypot(wx - bx, wy - by) <= 9.0)] = DIRT
    bgra = np.zeros((H, W, 4), dtype=np.uint8)
    bgra[..., 0], bgra[..., 1], bgra[..., 2], bgra[..., 3] = img[..., 2], img[..., 1], img[..., 0], 255
    q = QImage(bgra.data, W, H, 4 * W, QImage.Format_RGB32).copy()
    # vector details
    p = QPainter(q)
    _line_color(p, WHITE)
    for sgn in (-1, 1):
        d = fence_at(dims, 45 * sgn)
        x1, y1 = proj(*ray(45 * sgn, d))
        p.drawLine(QPointF(*proj(0, 0)), QPointF(x1, y1))
    # wall
    pts = [proj(*ray(a, fence_at(dims, a))) for a in range(-45, 46)]
    poly = QPolygonF([QPointF(x, y) for x, y in pts] + [QPointF(x, y - WALL_PX) for x, y in reversed(pts)])
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(*WALL))
    p.drawPolygon(poly)
    _line_color(p, YELLOW)
    for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
        p.drawLine(QPointF(xa, ya - WALL_PX), QPointF(xb, yb - WALL_PX))
    for sgn in (-1, 1):
        x, y = proj(*ray(45 * sgn, fence_at(dims, 45 * sgn)))
        p.drawLine(QPointF(x, y), QPointF(x, y - WALL_PX - 12))
    font = PixelFont()
    for a in (-40, -21, 0, 21, 40):
        d = fence_at(dims, a)
        x, y = proj(*ray(a, d))
        s = str(int(round(d)))
        font.text(p, int(x - 8), int(y - WALL_PX + 1), s, WHITE)
    # bases, plate, rubber, batter's boxes
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(*WHITE))
    for bx, by in BASES[1:4]:
        x, y = proj(bx, by)
        p.drawRect(QRect(int(x) - 1, int(y) - 1, 3, 2))
    x, y = proj(0, 0)
    p.drawRect(QRect(int(x) - 1, int(y), 3, 1))
    x, y = proj(0, 60.5)
    p.drawRect(QRect(int(x) - 1, int(y), 3, 1))
    _line_color(p, (235, 235, 220))
    for sgn in (-1, 1):
        x0, y0 = proj(sgn * 3.5, -3)
        x1, y1 = proj(sgn * 7.5, 3)
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRect(int(min(x0, x1)), int(min(y0, y1)), int(abs(x1 - x0)) + 1, int(abs(y1 - y0)) + 1))
    p.end()
    return q


def _line_color(p: QPainter, rgb):
    pen = p.pen()
    pen.setColor(QColor(*rgb))
    pen.setWidth(1)
    p.setPen(pen)


# ----------------------------------------------------------------------------- one animated event
class Play:
    """Animation timeline for one event of the game log (all positions are functions of the frame)."""

    def __init__(self, v: "RetroViewer", i: int):
        self.v = v
        self.i = i
        e = self.e = v.events[i]
        self.rng = random.Random(v.seed * 7919 + i)
        self.top = e.get("top", True)
        self.bat_col, self.fld_col = (v.col_away, v.col_home) if self.top else (v.col_home, v.col_away)
        self.balls = []        # (f0, f1, (x,y,z), (x,y,z), arc_height, ground)
        self.fmoves = {}       # pos -> [(f0, f1, (x,y), (x,y))]
        self.runners = []      # dicts
        self.pitches = []      # (f_end, kind, balls, strikes)
        self.banner = None     # (f0, text, rgb, sub)
        self.flashes = []      # (f0, x, y, text)
        self.sounds = []       # (frame, name)
        self.fireworks = []    # (f0, x, y, rgb)
        self.batter = None     # (pid, side) shown at the plate until it becomes a runner
        self.batter_until = 10 ** 9
        self.swing_f = None
        self.pitcher_pid = e.get("pitcher") or v.cur_pitcher.get(i)
        self.pitcher_walk = None
        self.t_result = 0
        self.length = 40
        self.hold = False
        getattr(self, "_build_" + e["type"], self._build_other)()

    # ---------------------------------------------------------------- helpers
    def add_ball(self, f0, f1, p0, p1, h=0.0, ground=False):
        self.balls.append((int(f0), max(int(f1), int(f0) + 1), p0, p1, h, ground))
        return max(int(f1), int(f0) + 1)

    def move(self, pos, f0, f1, to, frm=None):
        lst = self.fmoves.setdefault(pos, [])
        start = frm if frm is not None else (lst[-1][3] if lst else FIELD_POS[pos])
        lst.append((int(f0), max(int(f1), int(f0) + 1), start, to))

    def fielder_at(self, pos, f):
        xy = FIELD_POS[pos]
        moving = False
        for f0, f1, a, b in self.fmoves.get(pos, []):
            if f >= f1:
                xy = b
            elif f >= f0:
                t = (f - f0) / (f1 - f0)
                xy = (lerp(a[0], b[0], t), lerp(a[1], b[1], t))
                moving = True
                break
            else:
                break
        return xy, moving

    def ball_at(self, f):
        last = None
        for f0, f1, a, b, h, ground in self.balls:
            if f0 <= f < f1:
                t = (f - f0) / (f1 - f0)
                x, y = lerp(a[0], b[0], t), lerp(a[1], b[1], t)
                z = lerp(a[2], b[2], t)
                if ground:
                    z += h * abs(math.sin(math.pi * t * 3)) * (1 - t)
                else:
                    z += 4 * h * t * (1 - t)
                return x, y, max(z, 0.0)
            if f >= f1:
                last = b
        if last is not None and self.hold:
            return last
        return None

    def add_runner(self, pid, u0, u1, f0, fpb=FPB, vanish=None, batter=False):
        dur = max(abs(u1 - u0) * fpb, 1)
        r = {"pid": pid, "u0": u0, "u1": u1, "f0": int(f0), "f1": int(f0 + dur), "vanish": vanish,
             "batter": batter}
        self.runners.append(r)
        if vanish is not None:
            x, y = base_xy(self.runner_u(r, vanish))
            self.flashes.append((vanish, x, y, "OUT"))
        return r

    @staticmethod
    def runner_u(r, f):
        if f <= r["f0"]:
            return r["u0"]
        if f >= r["f1"]:
            return r["u1"]
        return lerp(r["u0"], r["u1"], (f - r["f0"]) / (r["f1"] - r["f0"]))

    def runners_at(self, f):
        out = []
        for r in self.runners:
            if r["vanish"] is not None and f >= r["vanish"]:
                continue
            if r["batter"] and f < r["f0"]:
                continue
            u = self.runner_u(r, f)
            if u >= 4.0 and r["u1"] >= 4.0 and f >= r["f1"]:
                continue   # scored and left the field
            out.append((r["pid"], u, r["f0"] <= f < r["f1"]))
        return out

    def scored_by(self, f) -> int:
        return sum(1 for r in self.runners if r["u1"] >= 4.0 and r["vanish"] is None and f >= r["f1"])

    def end_frame(self, extra=30):
        ends = [b[1] for b in self.balls] + [r["f1"] for r in self.runners] + [self.t_result]
        ends += [m[1] for lst in self.fmoves.values() for m in lst]
        if self.banner:
            ends.append(self.banner[0] + 24)
        return max(ends) + extra

    # ---------------------------------------------------------------- pitch sequence (cosmetic)
    def pitch_sequence(self, n, res):
        rng = self.rng
        final = {"K": "S", "BB": "B"}.get(res, "X")
        n = max(1, min(int(n or 1), 12))
        n = max(n, 3 if final == "S" else 4 if final == "B" else 1)
        pre = n - 1
        if final == "B":
            nb = 3
        elif final == "S":
            nb = rng.randint(0, min(3, pre - 2))
        else:
            nb = rng.randint(0, min(3, pre)) if pre else 0
        seq = ["B"] * nb + ["S"] * (pre - nb)
        rng.shuffle(seq)
        out, b, s = [], 0, 0
        for kind in seq:
            if kind == "B":
                b += 1
            else:
                s = min(s + 1, 2)
            out.append((kind, b, s))
        out.append((final, 4 if final == "B" else b, 3 if final == "S" else s))
        return out

    def add_pitches(self, seq, f0=0):
        """Animate pitches; returns the frame at which the last pitch reaches the plate."""
        if not self.v.all_pitches:
            seq = seq[-1:]
        f = f0
        t_plate = f0
        for j, (kind, b, s) in enumerate(seq):
            rel = f + 6
            t_plate = f + 12
            last = j == len(seq) - 1
            end_x = 0.0 if (kind != "B" or last) else self.rng.choice((-3.5, 3.5))
            self.add_ball(rel, t_plate, (0.0, 55.0, 6.0), (end_x, 0.5, 2.5 if kind != "B" else 1.0), 1.5)
            self.sounds.append((rel, "pitch"))
            if not last:
                self.add_ball(t_plate, t_plate + 1, (end_x, -6.0, 2.0), (end_x, -6.0, 2.0))
            self.pitches.append((t_plate + 1, kind, b, s))
            f += PITCH_F
        return t_plate

    # ---------------------------------------------------------------- event builders
    def _runner_targets(self, include_batter=True):
        """Map every runner (and the batter) to its destination from the before/after snapshots."""
        e = self.e
        before, after = e["before"]["bases"], e["after"]["bases"]
        scored = set(e.get("scored", []))
        moves = []
        for k in range(3):
            pid = before[k]
            if pid is None:
                continue
            if pid in after:
                moves.append((pid, k + 1, after.index(pid) + 1, False))
            elif pid in scored:
                moves.append((pid, k + 1, 4, False))
            else:
                moves.append((pid, k + 1, None, False))   # put out
        b = e.get("batter")
        if include_batter and b is not None:
            if b in after:
                moves.append((b, 0, after.index(b) + 1, True))
            elif b in scored:
                moves.append((b, 0, 4, True))
            else:
                moves.append((b, 0, None, True))
        return moves

    def _build_half(self):
        e = self.e
        side = "TOP" if self.top else "BOT"
        self.banner = (2, f"{side} OF THE {ordinal(e['inning'])}", YELLOW, None)
        self.pitcher_pid = e.get("pitcher")
        self.length = 55

    def _build_pitching(self):
        e = self.e
        self.pitcher_pid = e.get("pitcher")
        start = (-170.0, 30.0) if self.rng.random() < 0.5 else (170.0, 30.0)
        self.pitcher_walk = (0, 40, start, FIELD_POS["P"])
        self.banner = (4, "PITCHING CHANGE", CYAN, short_name(self.v.name(e.get("pitcher"))))
        self.length = 70

    def _build_ghost(self):
        e = self.e
        self.add_runner(e.get("runner"), 0.0, 2.0, 0, fpb=18)
        self.banner = (2, "RUNNER ON 2ND", CYAN, None)
        self.t_result = 36
        self.length = 60

    def _build_final(self):
        e = self.e
        a, h = e["after"]["score"]
        self.banner = (4, "FINAL", YELLOW, f"{self.v.away} {a}  {self.v.home} {h}")
        for j in range(8):
            self.fireworks.append((10 + j * 14, self.rng.uniform(40, 280), self.rng.uniform(48, 90),
                                   self.rng.choice(CROWD)))
        self.sounds.append((4, "fanfare"))
        self.length = 150
        self.hold = True

    def _build_other(self):
        self.length = 30

    def _build_wp(self, passed=False):
        t = self.add_pitches([("B", 0, 0)])
        back = (self.rng.uniform(-20, 20), -38.0, 0.0)
        self.add_ball(t, t + 14, (0.0, 0.0, 1.0), back, 3.0, ground=True)
        self.move("C", t + 2, t + 18, (back[0], back[1] + 4))
        for pid, u0, u1, _b in self._runner_targets(include_batter=False):
            self.add_runner(pid, u0, u1 if u1 is not None else u0 + 1, t + 2)
        self.t_result = t + 4
        self.banner = (t + 2, "PASSED BALL!" if self.e["type"] == "pb" else "WILD PITCH!", AMBER, None)
        self.length = self.end_frame(20)

    def _build_pb(self):
        self._build_wp(True)

    def _build_steal(self):
        t = self.add_pitches([("S" if self.rng.random() < 0.5 else "B", 0, 0)])
        moves = self._runner_targets(include_batter=False)
        caught = False
        for pid, u0, u1, _b in moves:
            if u1 == u0:
                self.add_runner(pid, u0, u0, 0)
                continue
            target = u0 + 1
            arrive = t + 2 + 18
            bx, by = BASES[target]
            cover = "3B" if target == 3 else ("SS" if self.rng.random() < 0.5 else "2B")
            self.move(cover, t - 4, arrive - 2, (bx + (-3 if target == 2 else 3), by - 2))
            self.add_ball(t + 2, arrive, (0.0, -6.0, 5.0), (bx, by, 3.0), 6.0)
            if u1 is None:
                caught = True
                self.add_runner(pid, u0, target, t - 8, fpb=26, vanish=arrive)
            else:
                self.add_runner(pid, u0, u1, t - 8, fpb=26)
        self.t_result = t + 20
        self.hold = True
        self.banner = (t + 20, "CAUGHT STEALING!" if caught else "STOLEN BASE!", RED if caught else GREEN_L, None)
        self.sounds.append((t + 20, "out" if caught else "cheer"))
        self.length = self.end_frame(20)

    def _build_pa(self):
        e = self.e
        v = self.v
        res = e.get("res", "OUT")
        b = e.get("batter")
        self.batter = (b, v.bat_side(b, self.pitcher_pid))
        t = self.add_pitches(self.pitch_sequence(e.get("np", 4), res))
        self.t_contact = t
        runs = len(e.get("scored", []))
        sub = f"{runs} RUN{'S' if runs > 1 else ''} SCORE{'S' if runs == 1 else ''}" if runs else None
        if v.is_walkoff(self.i):
            title, col = "WALK-OFF!", YELLOW
        else:
            title, col = BANNERS.get(res, res), WHITE
        if res == "K":
            if self.rng.random() < 0.55:
                self.swing_f = t - 2
            self.batter_until = t + 22
            self.t_result = t + 2
            self.banner = (t + 2, title, RED, sub)
            self.sounds.append((t + 2, "strikeout"))
            self.length = t + 55
            return
        if res in ("BB", "HBP"):
            self.batter_until = t + 4
            for pid, u0, u1, isb in self._runner_targets():
                self.add_runner(pid, u0, u1 if u1 is not None else u0, t + 4, fpb=34, batter=isb)
            self.t_result = t + 4
            self.banner = (t + 4, title, CYAN, sub)
            self.length = self.end_frame(25)
            return
        self.swing_f = t - 1
        self.batter_until = t + 1
        self.sounds.append((t, "hit"))
        if res == "HR":
            self._home_run(t, title, sub)
        elif res in ("1B", "2B", "3B"):
            self._base_hit(t, res, title, sub)
        else:
            self._out_play(t, res, title, sub)
        self.length = self.end_frame(28)

    # ---------------------------------------------------------------- balls in play
    def _home_run(self, t, title, sub):
        e, rng = self.e, self.rng
        phi = e.get("phi", 0.0)
        d = self.v.fence(phi)
        land = ray(phi, d + rng.uniform(25, 60))
        h = 95.0 if e.get("bb") == "FB" else 65.0
        flight = 52
        self.add_ball(t, t + flight, (0.0, 1.0, 3.0), (land[0], land[1], 25.0), h)
        pos = e.get("pos", "CF")
        if pos in FIELD_POS:
            self.move(pos, t + 2, t + flight - 6, ray(phi, d - 6))
        for pid, u0, u1, isb in self._runner_targets():
            self.add_runner(pid, u0, 4.0, t + 12, fpb=24, batter=isb)
        self.t_result = t + flight - 8
        self.banner = (t + flight - 8, title, YELLOW, sub)
        self.sounds += [(t + flight - 8, "homer"), (t + flight, "cheer")]
        for j in range(5):
            self.fireworks.append((t + flight - 4 + j * 9, rng.uniform(60, 260), rng.uniform(46, 80),
                                   rng.choice(CROWD)))
        self.cheer_from = t + flight - 8

    def _throw(self, f0, a, b, speed=13.0, h=6.0):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        f1 = f0 + max(6, int(d / speed))
        self.add_ball(f0, f1, (a[0], a[1], 5.0), (b[0], b[1], 4.0), h)
        return f1

    def _catch_point(self, pos, bb, phi):
        rng = self.rng
        if pos == "C":
            return rng.uniform(-14, 14), rng.uniform(-8, 10)
        fx, fy = FIELD_POS.get(pos, FIELD_POS["CF"])
        rf = math.hypot(fx, fy)
        if pos == "P":
            return ray(phi, rng.uniform(40, 62))
        if bb == "GB":
            return ray(phi, min(rf, 150.0) * rng.uniform(0.9, 1.0))
        if bb == "LD":
            return ray(phi, rf * rng.uniform(0.9, 1.04))
        if bb == "FB":
            if pos in ("LF", "CF", "RF"):
                return ray(phi, min(max(rf + rng.uniform(-40, 35), 170.0), self.v.fence(phi) - 12))
            return ray(phi, rf + rng.uniform(0, 30))
        return ray(phi, max(rf * 0.75, 35.0))

    def _flight(self, t, bb, dest, ground=None):
        d = math.hypot(*dest)
        if bb == "GB" or ground:
            f = max(10, int(d / 8.5))
            return self.add_ball(t, t + f, (0.0, 1.0, 2.0), (dest[0], dest[1], 0.5), 4.0, ground=True)
        h, speed = {"LD": (12.0, 11.0), "FB": (85.0, 7.0), "PU": (105.0, 3.2)}.get(bb, (40.0, 8.0))
        f = max(10, int(d / speed))
        if bb == "PU":
            f = max(f, 38)
        return self.add_ball(t, t + f, (0.0, 1.0, 3.0), (dest[0], dest[1], 5.0), h)

    def _base_hit(self, t, res, title, sub):
        e, rng, v = self.e, self.rng, self.v
        phi, bb = e.get("phi", 0.0), e.get("bb", "GB")
        pos = e.get("pos", "CF")
        D = v.fence(phi)
        if e.get("infield_hit"):
            catch = self._catch_point(pos, "GB", phi)
            tc = self._flight(t, "GB", catch)
            self.move(pos, t + 1, tc, catch)
            self.move("1B", t + 2, t + 14, (BASES[1][0] - 2, BASES[1][1]))
            t_arr = self._throw(tc + 6, catch, BASES[1], speed=10.0)
            rest = catch
            t_rest = tc
            self.t_result = t_arr
        else:
            if res == "1B":
                r_land = rng.uniform(150, 215) if bb != "GB" else rng.uniform(185, 225)
            elif res == "2B":
                r_land = min(D - 20, rng.uniform(265, 335))
            else:
                r_land = D - 20
            phi_l = phi
            if res != "1B" and bb == "GB":
                phi_l = math.copysign(min(abs(phi) + 6, 44.0), phi or 1.0)   # down the line
            land = ray(phi_l, r_land)
            t_land = self._flight(t, bb, land, ground=(bb == "GB"))
            rest_r = r_land + 15 if res == "1B" else D - 4
            rest = ray(phi_l, rest_r)
            t_rest = self.add_ball(t_land, t_land + int((rest_r - r_land) / 4) + 4, (land[0], land[1], 0.5),
                                   (rest[0], rest[1], 0.5), 2.0, ground=True)
            if pos in FIELD_POS:
                self.move(pos, t + 4, t_rest + 6, rest)
            cut = (0.0, 120.0) if res == "1B" else ((-30.0, 150.0) if phi_l < 0 else (30.0, 150.0))
            self._throw(t_rest + 10, rest, cut, speed=14.0, h=14.0)
            self.t_result = t_land
        self.hold = True
        for pid, u0, u1, isb in self._runner_targets():
            if u1 is None:          # thrown out on the bases
                tgt = min(u0 + 2, 4)
                self.add_runner(pid, u0, tgt, t + 2, batter=isb, vanish=int(t + 2 + (tgt - u0) * FPB * 0.97))
            else:
                self.add_runner(pid, u0, u1, t + 2, batter=isb)
        self.banner = (self.t_result, title, GREEN_L if res == "1B" else YELLOW, sub)
        if sub:
            self.sounds.append((self.t_result + 20, "cheer"))

    def _out_play(self, t, res, title, sub):
        e, rng = self.e, self.rng
        phi, bb = e.get("phi", 0.0), e.get("bb", "GB")
        pos = e.get("pos", "SS")
        if pos not in FIELD_POS:
            pos = "SS"
        catch = self._catch_point(pos, bb, phi)
        tc = self._flight(t, bb, catch)
        self.move(pos, t + 1, tc, catch)
        self.hold = True
        moves = self._runner_targets()
        outs_moves = [m for m in moves if m[2] is None]
        t_out = tc
        if res == "E":
            past = (catch[0] * 1.1, catch[1] * 1.1)
            t2 = self.add_ball(tc, tc + 10, (catch[0], catch[1], 0.5), (past[0], past[1], 0.0), 2.0, ground=True)
            self.move(pos, tc + 2, t2 + 6, past)
            self.t_result = tc
            for pid, u0, u1, isb in moves:
                self.add_runner(pid, u0, u1 if u1 is not None else u0 + 1, t + 2, batter=isb)
            self.banner = (tc, title, RED, sub)
            self.sounds.append((tc, "error"))
            return
        if bb == "GB":
            if res == "DP":
                cover = "2B" if pos in ("SS", "3B", "P", "C", "LF") else "SS"
                self.move(cover, t + 2, t + 16, (BASES[2][0] + (3 if cover == "2B" else -3), BASES[2][1] - 3))
                self.move("1B", t + 2, t + 14, (BASES[1][0] - 2, BASES[1][1]))
                t1 = self._throw(tc + 3, catch, BASES[2])
                t_out = self._throw(t1 + 3, BASES[2], BASES[1], speed=15.0)
                outs_at = {1: t1, 0: t_out}
            elif res == "FC":
                forced = [m for m in outs_moves if not m[3]]
                base = (forced[0][1] + 1) if forced else 2
                cover = {2: "2B" if pos in ("SS", "3B", "P") else "SS", 3: "3B", 4: "C"}.get(base, "SS")
                if cover == pos:
                    cover = "SS" if pos == "2B" else "2B"
                bx, by = BASES[base]
                self.move(cover, t + 2, t + 16, (bx, by - 3))
                t_out = self._throw(tc + 3, catch, (bx, by))
                outs_at = {base - 1: t_out}
            else:
                if pos == "1B":
                    t_out = tc + 10
                    self.move("1B", tc, t_out, BASES[1])
                    self.add_ball(tc, t_out, (catch[0], catch[1], 3.0), (BASES[1][0], BASES[1][1], 3.0))
                else:
                    self.move("1B", t + 2, t + 14, (BASES[1][0] - 2, BASES[1][1]))
                    t_out = self._throw(tc + 4, catch, BASES[1])
                outs_at = {0: t_out}
            for pid, u0, u1, isb in moves:
                if u1 is None:
                    when = outs_at.get(u0, t_out)
                    self.add_runner(pid, u0, u0 + 1, t + 2, batter=isb, vanish=when)
                else:
                    self.add_runner(pid, u0, u1, t + 2, batter=isb)
        else:
            # caught in the air: runners hold, then tag up
            t_out = tc
            thrown_home = [m for m in outs_moves if not m[3] and m[1] == 3]
            for pid, u0, u1, isb in moves:
                if isb:
                    self.add_runner(pid, 0, 1, t + 2, batter=True, vanish=tc + 2)
                elif u1 is None:
                    if res == "DP":    # doubled off
                        t_d = self._throw(tc + 3, catch, BASES[u0])
                        self.add_runner(pid, u0, u0 + 0.4, t + 2, vanish=t_d)
                    else:              # tagged and thrown out at home
                        t_h = self._throw(tc + 4, catch, (0.0, 0.0), speed=15.0)
                        self.add_runner(pid, u0, 4, tc + 1, vanish=t_h)
                else:
                    self.add_runner(pid, u0, u1, tc + 1)
            if res == "SF" and not thrown_home:
                self._throw(tc + 8, catch, (0.0, 2.0), speed=13.0, h=12.0)
            elif not thrown_home and res != "DP":
                self._throw(tc + 6, catch, (0.0, 118.0) if catch[1] > 130 else FIELD_POS["P"], speed=12.0)
        self.t_result = t_out
        third = self.e["after"]["outs"] >= 3
        self.banner = (t_out, "SIDE RETIRED" if third and res == "OUT" else title, RED if res != "SF" else GREEN_L,
                       sub)
        self.sounds.append((tc, "catch"))
        self.sounds.append((t_out, "out"))


# ----------------------------------------------------------------------------- the viewer
class Screen(QWidget):
    """Shows the framebuffer scaled with hard pixel edges (optionally with CRT scanlines)."""

    def __init__(self, viewer):
        super().__init__()
        self.v = viewer
        self.setMinimumSize(W * 2, H * 2)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        fb = self.v.fb
        s = min(self.width() / W, self.height() / H)
        if s >= 2:
            s = math.floor(s)     # integer scale = crisp pixels
        tw, th = int(W * s), int(H * s)
        x0, y0 = (self.width() - tw) // 2, (self.height() - th) // 2
        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        p.drawImage(QRect(x0, y0, tw, th), fb)
        if self.v.scanlines and s >= 2:
            c = QColor(0, 0, 0, 70)
            step = int(s)
            hgt = max(1, step // 3)
            for y in range(y0 + step - hgt, y0 + th, step):
                p.fillRect(x0, y, tw, hgt, c)
        p.end()


class RetroViewer(QWidget):
    """Animated replay of one simulated game (needs the game's ``events``)."""

    def __init__(self, game: dict, league, parent=None):
        super().__init__(parent)
        self.g = game
        self.lg = league
        self.events = list(game.get("events") or [])
        if not self.events:
            raise ValueError("This game has no event log - re-run it as a single game.")
        self.away, self.home = game["away"], game["home"]
        self.col_away, self.col_home = team_colors(self.away, self.home)
        self.seed = zlib.crc32(f"{game.get('id')}{self.away}{self.home}{game.get('away_runs')}".encode())
        park = league.parks.get(game.get("park")) if league is not None else None
        self.park_name = ascii_upper(park.name) if park is not None else "NEUTRAL PARK"
        self.dims = fence_dims(park)
        self.font = PixelFont()
        self.bg = [render_field(self.dims, self.seed % 1000, k) for k in (0, 1)]
        self.fb = QImage(W, H, QImage.Format_RGB32)
        self.all_pitches = True
        self.scanlines = True
        self.sound_on = False
        self._sfx = None
        self.speed = 1.0
        self._precompute()
        self.idx = 0
        self.frame = 0.0
        self.play = None
        self.playing = False
        self._last_sound_frame = -1
        self._build_ui()
        self.timer = QTimer(self)
        self.timer.setInterval(int(1000 / FPS))
        self.timer.timeout.connect(self.tick)
        self.jump(0)

    # ---------------------------------------------------------------- data
    def name(self, pid) -> str:
        p = self.lg.players.get(pid) if (self.lg is not None and pid is not None) else None
        return p.name if p else (str(pid) if pid is not None else "")

    def bat_side(self, batter, pitcher) -> str:
        p = self.lg.players.get(batter) if self.lg is not None else None
        b = getattr(p, "bats", "R") or "R"
        if b == "S":
            q = self.lg.players.get(pitcher) if self.lg is not None else None
            b = "L" if getattr(q, "throws", "R") == "R" else "R"
        return "L" if b == "L" else "R"

    def fence(self, phi: float) -> float:
        return fence_at(self.dims, phi)

    def is_walkoff(self, i: int) -> bool:
        e = self.events[i]
        if e.get("top") or e.get("inning", 0) < 9:
            return False
        rest = [x for x in self.events[i + 1:] if x["type"] != "final"]
        a, h = e["after"]["score"]
        return not rest and h > a and e["before"]["score"][1] <= e["before"]["score"][0]

    def _precompute(self):
        """Line score, hits, errors, pitch counts and batter lines at the start of every event."""
        lines = {True: [], False: []}
        he = {"away": [0, 0], "home": [0, 0]}
        np_by = {}
        bat_line = {}
        cur_p = {True: None, False: None}
        self.state0, self.cur_pitcher = [], {}
        for i, e in enumerate(self.events):
            top = e.get("top", True)
            if e["type"] == "half":
                lines[top].append(0)
                cur_p[top] = e.get("pitcher")
            if e["type"] == "pitching":
                cur_p[top] = e.get("pitcher")
            self.cur_pitcher[i] = cur_p[top]
            self.state0.append({"away_line": list(lines[True]), "home_line": list(lines[False]),
                                "he": {k: list(v) for k, v in he.items()}, "np": dict(np_by),
                                "bat": {k: list(v) for k, v in bat_line.items()}})
            if lines[top]:
                lines[top][-1] += len(e.get("scored", []))
            if e["type"] == "pa":
                res = e.get("res")
                bside, fside = ("away", "home") if top else ("home", "away")
                if res in ("1B", "2B", "3B", "HR"):
                    he[bside][0] += 1
                if res == "E":
                    he[fside][1] += 1
                pid = e.get("pitcher")
                np_by[pid] = np_by.get(pid, 0) + e.get("np", 0)
                bl = bat_line.setdefault(e.get("batter"), [0, 0])
                if res not in ("BB", "HBP", "SF"):
                    bl[1] += 1
                if res in ("1B", "2B", "3B", "HR"):
                    bl[0] += 1
        self.state0.append({"away_line": list(lines[True]), "home_line": list(lines[False]),
                            "he": {k: list(v) for k, v in he.items()}, "np": dict(np_by),
                            "bat": {k: list(v) for k, v in bat_line.items()}})

    # ---------------------------------------------------------------- UI
    def _build_ui(self):
        self.screen = Screen(self)
        self.b_restart = QPushButton("|<< Restart")
        self.b_prev = QPushButton("<< Prev")
        self.b_play = QPushButton("Play")
        self.b_next = QPushButton("Next >>")
        self.b_end = QPushButton("End >>|")
        self.speed_box = QComboBox()
        for lab, sp in SPEEDS:
            self.speed_box.addItem(lab, sp)
        self.speed_box.setCurrentIndex(1)
        self.speed_box.currentIndexChanged.connect(lambda _: setattr(self, "speed", self.speed_box.currentData()))
        self.pitch_box = QComboBox()
        self.pitch_box.addItems(["Every pitch", "Final pitch only"])
        self.pitch_box.currentIndexChanged.connect(self._pitch_mode)
        self.cb_scan = QCheckBox("Scanlines")
        self.cb_scan.setChecked(True)
        self.cb_scan.toggled.connect(self._scan)
        self.cb_sound = QCheckBox("Sound")
        self.cb_sound.toggled.connect(self._sound)
        self.b_restart.clicked.connect(lambda: self.jump(0))
        self.b_prev.clicked.connect(lambda: self.jump(max(self.idx - 1, 0)))
        self.b_next.clicked.connect(lambda: self.jump(min(self.idx + 1, len(self.events) - 1)))
        self.b_end.clicked.connect(lambda: self.jump(len(self.events) - 1))
        self.b_play.clicked.connect(self.toggle)
        ctl = QHBoxLayout()
        for w_ in (self.b_restart, self.b_prev, self.b_play, self.b_next, self.b_end):
            ctl.addWidget(w_)
        ctl.addSpacing(12)
        ctl.addWidget(QLabel("Speed"))
        ctl.addWidget(self.speed_box)
        ctl.addWidget(self.pitch_box)
        ctl.addWidget(self.cb_scan)
        ctl.addWidget(self.cb_sound)
        ctl.addStretch(1)
        self.list = QListWidget()
        self.list.setMinimumWidth(260)
        for e in self.events:
            it = QListWidgetItem(self._event_label(e))
            if e["type"] in ("half", "final"):
                f = it.font()
                f.setBold(True)
                it.setFont(f)
            self.list.addItem(it)
        self.list.currentRowChanged.connect(self._list_jump)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(self.screen, 1)
        lv.addLayout(ctl)
        sp = QSplitter()
        sp.addWidget(left)
        sp.addWidget(self.list)
        sp.setStretchFactor(0, 4)
        sp.setStretchFactor(1, 1)
        v = QVBoxLayout(self)
        v.addWidget(sp)
        for key, fn in ((Qt.Key_Space, self.toggle), (Qt.Key_Right, self.b_next.click),
                        (Qt.Key_Left, self.b_prev.click), (Qt.Key_Home, self.b_restart.click),
                        (Qt.Key_End, self.b_end.click)):
            QShortcut(QKeySequence(key), self, activated=fn)

    def _event_label(self, e) -> str:
        t = e["type"]
        if t == "half":
            return f"--- {'Top' if e['top'] else 'Bottom'} {e['inning']} ---"
        if t == "final":
            a, h = e["after"]["score"]
            return f"FINAL: {self.away} {a}, {self.home} {h}"
        txt = "; ".join(e.get("text") or [])
        if t == "pitching":
            txt = txt or f"Pitching change: {self.name(e.get('pitcher'))}"
        return f"  {txt}" if txt else f"  ({t})"

    def _list_jump(self, row):
        if row >= 0 and row != self.idx:
            self.jump(row, keep_playing=True)

    def _pitch_mode(self, i):
        self.all_pitches = i == 0
        self.jump(self.idx, keep_playing=True)

    def _scan(self, on):
        self.scanlines = on
        self.screen.update()

    def _sound(self, on):
        self.sound_on = on
        if on and self._sfx is None:
            self._sfx = Sfx()

    # ---------------------------------------------------------------- transport
    def toggle(self):
        self.playing = not self.playing
        self.b_play.setText("Pause" if self.playing else "Play")
        if self.playing:
            if self.idx == len(self.events) - 1 and self.frame >= self.play.length - 1:
                self.jump(0, keep_playing=True)
            self.timer.start()
        else:
            self.timer.stop()

    def jump(self, i: int, keep_playing: bool = False):
        self.idx = i
        self.frame = 0.0
        self._last_sound_frame = -1
        self.play = Play(self, i)
        if not keep_playing and self.playing:
            self.toggle()
        self.list.blockSignals(True)
        self.list.setCurrentRow(i)
        self.list.blockSignals(False)
        self.redraw()

    def tick(self):
        self.advance(self.speed)

    def advance(self, n: float):
        """Advance the animation by ``n`` frames (moving on to the next event when one finishes)."""
        self.frame += n
        while self.frame >= self.play.length:
            if self.idx >= len(self.events) - 1:
                self.frame = self.play.length - 1
                if self.playing:
                    self.toggle()
                break
            rest = self.frame - self.play.length
            self.jump(self.idx + 1, keep_playing=True)
            self.frame = rest
        self._fire_sounds()
        self.redraw()

    def _fire_sounds(self):
        if not (self.sound_on and self._sfx and self.speed <= 4):
            self._last_sound_frame = int(self.frame)
            return
        f = int(self.frame)
        for fr, name in self.play.sounds:
            if self._last_sound_frame < fr <= f:
                self._sfx.play(name)
        self._last_sound_frame = f

    def redraw(self):
        self.render_frame(int(self.frame))
        self.screen.update()

    # ---------------------------------------------------------------- drawing
    def render_frame(self, f: int) -> QImage:
        pl = self.play
        cheering = (pl.e.get("res") == "HR" and f >= getattr(pl, "cheer_from", 10 ** 9)) or \
                   (pl.e["type"] == "final") or pl.scored_by(f) > 0
        p = QPainter(self.fb)
        p.drawImage(0, 0, self.bg[(f // 4) % 2 if cheering else 0])
        self._draw_actors(p, pl, f)
        self._draw_fireworks(p, pl, f)
        self._draw_hud(p, pl, f)
        self._draw_ticker(p, pl, f)
        self._draw_banner(p, pl, f)
        p.end()
        return self.fb

    def _sprite(self, p, x, y, jersey, pose="stand", frame=0, cap=None, small=False, pants=(232, 232, 232)):
        """A tiny ballplayer whose feet are at (x, y)."""
        x, y = int(round(x)), int(round(y))
        cap = cap or jersey
        c = lambda rgb: QColor(*rgb)  # noqa: E731
        if small:
            p.fillRect(x - 1, y - 6, 3, 1, c(cap))
            p.fillRect(x - 1, y - 5, 3, 1, c(SKIN))
            p.fillRect(x - 1, y - 4, 3, 2, c(jersey))
            if pose == "run" and frame:
                p.fillRect(x - 2, y - 2, 1, 2, c(pants))
                p.fillRect(x + 1, y - 2, 1, 2, c(pants))
            else:
                p.fillRect(x - 1, y - 2, 1, 2, c(pants))
                p.fillRect(x + 1, y - 2, 1, 2, c(pants))
            return
        if pose == "crouch":
            p.fillRect(x - 2, y - 6, 5, 1, c(cap))
            p.fillRect(x - 1, y - 5, 3, 1, c(SKIN))
            p.fillRect(x - 2, y - 4, 5, 3, c(jersey))
            p.fillRect(x - 2, y - 1, 2, 1, c(pants))
            p.fillRect(x + 1, y - 1, 2, 1, c(pants))
            return
        p.fillRect(x - 1, y - 9, 3, 1, c(cap))
        p.fillRect(x - 1, y - 8, 3, 2, c(SKIN))
        p.fillRect(x - 1, y - 6, 3, 3, c(jersey))
        if pose == "windup":
            p.fillRect(x + 2, y - 10, 1, 3, c(jersey))
            p.fillRect(x - 2, y - 6, 1, 2, c(jersey))
        elif pose == "throw":
            p.fillRect(x - 3, y - 7, 2, 1, c(jersey))
            p.fillRect(x + 2, y - 6, 2, 1, c(jersey))
        else:
            p.fillRect(x - 2, y - 6, 1, 2, c(jersey))
            p.fillRect(x + 2, y - 6, 1, 2, c(jersey))
        if pose == "run":
            if frame:
                p.fillRect(x - 2, y - 3, 1, 3, c(pants))
                p.fillRect(x + 1, y - 3, 1, 2, c(pants))
            else:
                p.fillRect(x - 1, y - 3, 1, 2, c(pants))
                p.fillRect(x + 2, y - 3, 1, 3, c(pants))
        else:
            p.fillRect(x - 1, y - 3, 1, 3, c(pants))
            p.fillRect(x + 1, y - 3, 1, 3, c(pants))

    def _draw_actors(self, p, pl, f):
        items = []   # (depth, callable)
        e = pl.e
        on_field = e["type"] not in ("final",)
        if on_field:
            for pos in FIELD_POS:
                if pos == "P":
                    continue
                (x, y), moving = pl.fielder_at(pos, f)
                pose = "crouch" if pos == "C" and not moving else ("run" if moving else "stand")
                items.append((y, ("f", x, y, pose, moving)))
            # pitcher
            if pl.pitcher_walk:
                f0, f1, a, b = pl.pitcher_walk
                t = min(max((f - f0) / (f1 - f0), 0.0), 1.0)
                px, py = lerp(a[0], b[0], t), lerp(a[1], b[1], t)
                items.append((py, ("f", px, py, "run" if t < 1 else "stand", t < 1)))
            else:
                (px, py), moving = pl.fielder_at("P", f)
                pose = "stand"
                for f_end, *_ in pl.pitches:
                    ps = f_end - PITCH_F
                    if ps <= f < ps + 6:
                        pose = "windup"
                    elif ps + 6 <= f < ps + 9:
                        pose = "throw"
                items.append((py, ("f", px, py, "run" if moving else pose, moving)))
            items.append((UMPIRE[1], ("u", UMPIRE[0], UMPIRE[1])))
        # batter at the plate
        if pl.batter and f < pl.batter_until:
            pid, side = pl.batter
            bx = -5.0 if side == "R" else 5.0
            swing = pl.swing_f is not None and pl.swing_f <= f < pl.swing_f + 5
            items.append((0.5, ("b", bx, 0.0, side, swing)))
        # runners
        for pid, u, moving in pl.runners_at(f):
            x, y = base_xy(u)
            items.append((y + 0.1, ("r", x, y, moving)))
        items.sort(key=lambda it: -it[0])
        for _, it in items:
            kind = it[0]
            if kind == "f":
                _, x, y, pose, moving = it
                sx, sy = proj(x, y)
                self._sprite(p, sx, sy, pl.fld_col, pose, (f // 4) % 2, small=y > 200)
            elif kind == "u":
                sx, sy = proj(it[1], it[2])
                self._sprite(p, sx, sy, (30, 30, 34), "stand", cap=(30, 30, 34), pants=(60, 60, 70))
            elif kind == "r":
                _, x, y, moving = it
                sx, sy = proj(x, y)
                self._sprite(p, sx, sy, pl.bat_col, "run" if moving else "stand", (f // 3) % 2)
            elif kind == "b":
                _, x, y, side, swing = it
                sx, sy = proj(x, y)
                self._sprite(p, sx, sy, pl.bat_col)
                bat = QColor(214, 170, 96)
                d = 1 if side == "R" else -1
                if swing:
                    p.fillRect(int(sx) + (1 if d > 0 else -6), int(sy) - 6, 6, 1, bat)
                else:
                    p.fillRect(int(sx) - 2 * d, int(sy) - 12, 1, 5, bat)
        # ball and shadow
        b = pl.ball_at(f)
        if b is not None:
            x, y, z = b
            gx, gy = proj(x, y)
            bx, by = proj(x, y, z)
            if 0 <= gy < TICK_Y and gy > HUD_H:
                p.fillRect(int(gx), int(gy), 2, 1, QColor(20, 60, 24))
            if HUD_H <= by < TICK_Y:
                size = 2 if z > 40 else 1
                p.fillRect(int(bx), int(by) - 1, size, size, QColor(*WHITE))
        # "OUT" flashes
        for f0, x, y, txt in pl.flashes:
            if f0 <= f < f0 + 18 and (f // 3) % 2 == 0:
                sx, sy = proj(x, y)
                self.font.text(p, int(sx) - 8, int(sy) - 20, txt, RED, shadow=BLACK)

    def _draw_fireworks(self, p, pl, f):
        for f0, cx, cy, rgb in pl.fireworks:
            t = f - f0
            if 0 <= t < 34:
                col = QColor(*rgb) if (t < 22 or (t // 2) % 2) else QColor(*WHITE)
                if t < 6:   # rising shell
                    p.fillRect(int(cx), int(cy + 30 - 5 * t), 1, 2, QColor(*WHITE))
                    continue
                r = (t - 6) * 1.5
                for k in range(18):
                    a = 2 * math.pi * k / 18
                    sz = 2 if t < 24 else 1
                    p.fillRect(int(cx + r * math.cos(a)), int(cy + r * math.sin(a) + 0.025 * (t - 6) ** 2),
                               sz, sz, col)

    def _draw_hud(self, p, pl, f):
        fnt = self.font
        e = pl.e
        st = self.state0[self.idx]
        p.fillRect(0, 0, W, HUD_H, QColor(8, 8, 16))
        p.fillRect(0, HUD_H - 1, W, 1, QColor(*AMBER))
        al, hl = list(st["away_line"]), list(st["home_line"])
        n_sc = pl.scored_by(f) + (len(e.get("scored", [])) if f >= pl.length - 1 else 0)
        n_sc = min(n_sc, len(e.get("scored", [])))
        cur = al if e.get("top", True) else hl
        if cur:
            cur[-1] += n_sc
        n_inn = max(len(al), len(hl), 9)
        first = max(1, n_inn - 8)
        x0 = 28
        for j in range(9):
            inn = first + j
            col = YELLOW if inn == e.get("inning") else GRAY
            fnt.text(p, x0 + j * 11 + (0 if inn < 10 else -3), 3, str(inn), col)
        fnt.text(p, x0 + 9 * 11 + 6, 3, "R", AMBER)
        fnt.text(p, x0 + 9 * 11 + 20, 3, "H", AMBER)
        fnt.text(p, x0 + 9 * 11 + 34, 3, "E", AMBER)
        he = st["he"]
        done = f >= pl.t_result
        res = e.get("res")
        add_h = 1 if (e["type"] == "pa" and res in ("1B", "2B", "3B", "HR") and done) else 0
        add_e = 1 if (e["type"] == "pa" and res == "E" and done) else 0
        for row, (abbr, line, key, rgb) in enumerate(((self.away, al, "away", self.col_away),
                                                       (self.home, hl, "home", self.col_home))):
            y = 13 + row * 10
            batting = (row == 0) == e.get("top", True)
            p.fillRect(2, y - 1, 3, 9, QColor(*rgb))
            fnt.text(p, 7, y, abbr[:3], YELLOW if batting else WHITE)
            for j in range(9):
                inn = first + j
                if inn <= len(line):
                    v = line[inn - 1]
                    fnt.text(p, x0 + j * 11 + (0 if v < 10 else -3), y, str(v), WHITE)
                elif row == 1 and e["type"] == "final" and inn == len(al) and len(hl) < len(al):
                    fnt.text(p, x0 + j * 11, y, "X", GRAY)
            runs = sum(line)
            hits = he[key][0] + (add_h if batting else 0)
            errs = he[key][1] + (add_e if not batting else 0)
            for k, val in enumerate((runs, hits, errs)):
                s = str(val)
                fnt.text(p, x0 + 9 * 11 + 6 + 14 * k - (6 if len(s) > 1 else 0), y, s, YELLOW if k == 0 else WHITE)
        # right block: inning, count, outs, bases
        rx = 190
        half = "^" if e.get("top", True) else "~"
        fnt.text(p, rx, 3, f"{half}{e.get('inning', 1)}", YELLOW)
        fnt.text(p, rx + 24, 3, self.park_name[:11], GRAY)
        balls = strikes = 0
        if e["type"] == "pa":
            for f_end, kind, b, s in pl.pitches:
                if f >= f_end and f < pl.t_result + 8:
                    balls, strikes = min(b, 4), min(s, 3)
        outs = e["after"]["outs"] if f >= pl.t_result else e["before"]["outs"]
        self._lights(p, rx, 13, "B", 3, balls, GREEN_L)
        self._lights(p, rx + 44, 13, "S", 2, strikes, AMBER)
        self._lights(p, rx, 23, "O", 2, min(outs, 2), RED)
        # base diamond
        bases = e["before"]["bases"] if f < max(pl.t_result, max((r["f1"] for r in pl.runners), default=0)) \
            else e["after"]["bases"]
        if e["type"] == "half":
            bases = [None, None, None]
        dx, dy = 300, 17
        for k, (ox, oy) in enumerate(((7, 0), (0, -7), (-7, 0))):
            col = QColor(*YELLOW) if bases[k] else QColor(60, 60, 80)
            p.fillRect(dx + ox - 2, dy + oy - 2, 5, 5, col)
        p.fillRect(dx - 1, dy + 6, 3, 2, QColor(*WHITE))

    def _lights(self, p, x, y, label, n, on, rgb):
        self.font.text(p, x, y, label, WHITE)
        for k in range(n):
            col = QColor(*rgb) if k < on else QColor(50, 50, 64)
            p.fillRect(x + 9 + k * 8, y + 1, 6, 6, col)

    def _draw_ticker(self, p, pl, f):
        fnt = self.font
        e = pl.e
        st = self.state0[self.idx]
        p.fillRect(0, TICK_Y, W, H - TICK_Y, QColor(8, 8, 16))
        p.fillRect(0, TICK_Y, W, 1, QColor(*AMBER))
        pit = pl.pitcher_pid
        if e["type"] == "pa":
            b = e.get("batter")
            h_ab = st["bat"].get(b, [0, 0])
            fnt.text(p, 3, TICK_Y + 3, f"AB {short_name(self.name(b))} {h_ab[0]}-{h_ab[1]}", WHITE)
        elif e["type"] == "half":
            fnt.text(p, 3, TICK_Y + 3, f"{self.away if e['top'] else self.home} BATTING", WHITE)
        if pit is not None and e["type"] != "final":
            np_ = st["np"].get(pit, 0) + (e.get("np", 0) if (e["type"] == "pa" and f >= pl.t_result) else 0)
            s = f"P {short_name(self.name(pit))} {np_}"
            fnt.text(p, W - 3 - fnt.width(s), TICK_Y + 3, s, CYAN)
        # line 2: play text
        if e["type"] == "pa" and f < pl.t_result:
            txt = f"NOW BATTING: {short_name(self.name(e.get('batter')))}"
            if e["before"]["bases"] != [None, None, None]:
                on = [str(k + 1) for k, x in enumerate(e["before"]["bases"]) if x]
                txt += f"  RUNNERS ON {','.join(on)}"
            txt += f"  {e['before']['outs']} OUT"
        elif e["type"] == "final":
            txt = f"FINAL  {self.away} {e['after']['score'][0]}  {self.home} {e['after']['score'][1]}"
        elif e["type"] == "half":
            txt = f"{self.park_name}"
        else:
            txt = "; ".join(e.get("text") or [])
        txt = ascii_upper(txt)
        maxc = (W - 6) // CW
        if len(txt) > maxc:
            off = int(max(f - pl.t_result, 0) / 2.5)
            loop = txt + "   *   "
            off %= len(loop)
            txt = (loop + loop)[off:off + maxc]
        fnt.text(p, 3, TICK_Y + 14, txt, AMBER)

    def _draw_banner(self, p, pl, f):
        if not pl.banner:
            return
        f0, text, rgb, sub = pl.banner
        if f < f0 or (not pl.hold and pl.e["type"] not in ("final",) and f > f0 + 70):
            return
        if pl.e["type"] == "final" or f < f0 + 70:
            fnt = self.font
            blink = (f // 4) % 2 == 0 and f < f0 + 24
            col = WHITE if blink else rgb
            scale = 2
            w_ = fnt.width(text, scale)
            if w_ > W - 8:
                scale = 1
                w_ = fnt.width(text, 1)
            x = (W - w_) // 2
            y = 84
            p.fillRect(x - 6, y - 5, w_ + 12, 7 * scale + 10 + (12 if sub else 0), QColor(0, 0, 0, 170))
            fnt.text(p, x, y, text, col, scale, shadow=BLACK)
            if sub:
                ws = fnt.width(sub)
                fnt.text(p, (W - ws) // 2, y + 7 * scale + 4, sub, WHITE)


# ----------------------------------------------------------------------------- chiptune sounds
class Sfx:
    """Square-wave and noise sound effects synthesised at start-up (Qt Multimedia, if available)."""
    NOTES = {"pitch": [(660, 0.03)], "hit": [("noise", 0.05), (990, 0.04)], "catch": [(330, 0.04)],
             "out": [(440, 0.06), (330, 0.06), (220, 0.09)], "strikeout": [(880, 0.05), (440, 0.05), (220, 0.12)],
             "error": [(200, 0.08), (180, 0.08)], "cheer": [("noise", 0.35)],
             "homer": [(523, 0.08), (659, 0.08), (784, 0.08), (1047, 0.2)],
             "fanfare": [(392, 0.1), (523, 0.1), (659, 0.1), (784, 0.25), (659, 0.08), (784, 0.3)]}

    def __init__(self):
        self.effects = {}
        try:
            import tempfile
            import wave
            import numpy as np
            from PySide6.QtMultimedia import QSoundEffect
            d = tempfile.mkdtemp(prefix="bbsim_sfx_")
            rate = 22050
            rng = np.random.default_rng(1)
            for name, notes in self.NOTES.items():
                chunks = []
                for freq, dur in notes:
                    n = int(rate * dur)
                    t = np.arange(n) / rate
                    if freq == "noise":
                        wv = rng.uniform(-1, 1, n) * np.linspace(1, 0, n)
                    else:
                        wv = np.sign(np.sin(2 * np.pi * freq * t)) * np.linspace(1, 0.3, n)
                    chunks.append(wv)
                data = (np.concatenate(chunks) * 0.25 * 32767).astype("<i2")
                path = f"{d}/{name}.wav"
                with wave.open(path, "wb") as w_:
                    w_.setnchannels(1)
                    w_.setsampwidth(2)
                    w_.setframerate(rate)
                    w_.writeframes(data.tobytes())
                se = QSoundEffect()
                se.setSource(QUrl.fromLocalFile(path))
                se.setVolume(0.5)
                self.effects[name] = se
        except Exception:
            self.effects = {}

    def play(self, name):
        se = self.effects.get(name)
        if se is not None:
            se.play()


class RetroViewerWindow(QWidget):
    """Stand-alone window around :class:`RetroViewer`."""

    def __init__(self, game: dict, league, parent=None, autoplay: bool = True):
        super().__init__(parent, Qt.Window)
        a, h = game["away"], game["home"]
        self.setWindowTitle(f"Pixel Park - {a} {game['away_runs']} @ {h} {game['home_runs']}")
        self.viewer = RetroViewer(game, league, self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.viewer)
        self.resize(1260, 760)
        if autoplay:
            self.viewer.toggle()

    def closeEvent(self, ev):
        self.viewer.timer.stop()
        super().closeEvent(ev)


def open_viewer(game: Optional[dict], league, parent=None, autoplay: bool = True) -> Optional[RetroViewerWindow]:
    if not game or not game.get("events"):
        return None
    w = RetroViewerWindow(game, league, parent, autoplay)
    w.show()
    return w

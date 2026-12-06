"""Matplotlib charts embedded in Qt."""
from __future__ import annotations

import math
import random

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

TYPE_COLOR = {"GB": "#8c6d31", "LD": "#d62728", "FB": "#1f77b4", "PU": "#9467bd"}
RESULT_MARK = {"out": "x", "1B": "o", "2B": "s", "3B": "^", "HR": "*", "E": "D"}


class Canvas(FigureCanvasQTAgg):
    def __init__(self, width=5, height=4, dpi=90):
        self.fig = Figure(figsize=(width, height), dpi=dpi, tight_layout=True)
        super().__init__(self.fig)

    def clear(self):
        self.fig.clear()


def _wall(park):
    """Outfield wall (x, y) points from the five standard dimensions."""
    d = dict(leftLine=330, leftCenter=375, center=400, rightCenter=375, rightLine=330)
    if park is not None and park.dims:
        d.update({k: v for k, v in park.dims.items() if v})
    angs = [-45, -22.5, 0, 22.5, 45]
    dists = [d["leftLine"], d["leftCenter"], d["center"], d["rightCenter"], d["rightLine"]]
    xs, ys = [], []
    for k in range(len(angs) - 1):
        for t in range(11):
            f = t / 10
            a = angs[k] + f * (angs[k + 1] - angs[k])
            r = dists[k] + f * (dists[k + 1] - dists[k])
            xs.append(r * math.sin(math.radians(a)))
            ys.append(r * math.cos(math.radians(a)))
    return xs, ys


def draw_field(ax, park=None, title=None):
    xs, ys = _wall(park)
    ax.fill(xs + [0], ys + [0], color="#cfe8c4", zorder=0)
    ax.plot(xs, ys, color="#2c5f2d", lw=2)
    ax.plot([0, xs[0]], [0, ys[0]], color="white", lw=1)
    ax.plot([0, xs[-1]], [0, ys[-1]], color="white", lw=1)
    b = 90 / math.sqrt(2)
    ax.fill([0, b, 0, -b], [0, b, 2 * b, b], color="#d9b38c", zorder=1)
    ax.plot([0, b, 0, -b, 0], [0, b, 2 * b, b, 0], color="white", lw=1, zorder=2)
    if park is not None and park.dims:
        d = park.dims
        for key, a in (("leftLine", -45), ("leftCenter", -22.5), ("center", 0), ("rightCenter", 22.5),
                       ("rightLine", 45)):
            if d.get(key):
                r = d[key]
                ax.text(r * 1.04 * math.sin(math.radians(a)), r * 1.04 * math.cos(math.radians(a)), str(r),
                        ha="center", va="center", fontsize=8, color="#2c5f2d")
    ax.set_aspect("equal")
    ax.set_xlim(-330, 330)
    ax.set_ylim(-20, 460)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)


def spray_points(balls, seed=1):
    """balls: iterable of (type, angle, hard, result) -> plotting coordinates."""
    rng = random.Random(seed)
    base = {"GB": (60, 140), "LD": (170, 300), "FB": (230, 360), "PU": (60, 170)}
    pts = []
    for t, ang, hard, res in balls:
        lo, hi = base.get(t, (100, 300))
        r = rng.uniform(lo, hi) * (1.12 if hard else 0.92)
        if res == "HR":
            r = rng.uniform(380, 440)
        a = math.radians(ang + rng.uniform(-1.5, 1.5))
        pts.append((r * math.sin(a), r * math.cos(a), t, res))
    return pts


def draw_spray(ax, balls, park=None, title=None):
    draw_field(ax, park, title)
    for x, y, t, res in spray_points(balls):
        ax.scatter([x], [y], s=14 if res != "HR" else 40, c=TYPE_COLOR.get(t, "k"),
                   marker=RESULT_MARK.get(res, "o"), alpha=0.7, zorder=5, linewidths=0.6)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker="o", ls="", label=t) for t, c in TYPE_COLOR.items()]
    handles += [Line2D([], [], color="k", marker=m, ls="", label=r) for r, m in RESULT_MARK.items()]
    ax.legend(handles=handles, loc="lower left", fontsize=7, ncol=2, frameon=False)


def draw_profile(fig, name, types, spray, extra=None):
    """Bar charts of a batted-ball profile."""
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.bar(["GB", "LD", "FB", "PU"], types, color=[TYPE_COLOR[k] for k in ("GB", "LD", "FB", "PU")])
    ax1.set_ylim(0, max(types) * 1.3 if types else 1)
    ax1.set_title("Batted-ball type", fontsize=9)
    for i, v in enumerate(types):
        ax1.text(i, v, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=8)
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.bar(["Pull", "Center", "Oppo"], spray, color=["#555", "#888", "#bbb"])
    ax2.set_ylim(0, max(spray) * 1.3 if spray else 1)
    ax2.set_title("Spray direction", fontsize=9)
    for i, v in enumerate(spray):
        ax2.text(i, v, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=8)
    fig.suptitle(name, fontsize=10)

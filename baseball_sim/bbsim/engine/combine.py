"""Methods for combining a batter's and a pitcher's outcome distributions.

All functions take three probability vectors over the same categories:
``b`` (batter), ``p`` (pitcher), ``l`` (league reference for this matchup), and
return a normalised vector.

odds_ratio  p_i ∝ b_i * p_i / l_i        (generalised Log5 / Tango odds-ratio method)
average     p_i = (b_i + p_i) / 2
weighted    p_i = w b_i + (1 - w) p_i
geometric   p_i ∝ sqrt(b_i * p_i)
batter      p_i = b_i
pitcher     p_i = p_i
league      p_i = l_i
"""
from __future__ import annotations

import math
from typing import Sequence

EPS = 1e-9


def _norm(v):
    s = sum(v)
    if s <= 0:
        n = len(v)
        return [1.0 / n] * n
    return [x / s for x in v]


def combine(b: Sequence[float], p: Sequence[float], l: Sequence[float], method: str = "odds_ratio",
            w: float = 0.5) -> list:
    if method == "odds_ratio":
        return _norm([max(bi, 0.0) * max(pi, 0.0) / max(li, EPS) for bi, pi, li in zip(b, p, l)])
    if method == "average":
        return _norm([(bi + pi) / 2 for bi, pi in zip(b, p)])
    if method == "weighted":
        return _norm([w * bi + (1 - w) * pi for bi, pi in zip(b, p)])
    if method == "geometric":
        return _norm([math.sqrt(max(bi, 0.0) * max(pi, 0.0)) for bi, pi in zip(b, p)])
    if method == "batter":
        return _norm(list(b))
    if method == "pitcher":
        return _norm(list(p))
    if method == "league":
        return _norm(list(l))
    raise ValueError(f"unknown combination method {method!r}")


def combine_binary(b: float, p: float, l: float, method: str = "odds_ratio", w: float = 0.5) -> float:
    """Combine two probabilities of a yes/no event (classic Log5 for odds_ratio)."""
    return combine((b, 1 - b), (p, 1 - p), (l, 1 - l), method, w)[0]


def log5(b: float, p: float, l: float) -> float:
    """Bill James' Log5 (identical to combine_binary with odds_ratio)."""
    num = b * p / l
    return num / (num + (1 - b) * (1 - p) / (1 - l))
